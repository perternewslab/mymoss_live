"""Per-connection video, screen audio and still images. Never touches a camera, a file or the network.

Camera and screen arrive as tagged-v1 packets carrying VP9, VP8 or H.264 frames.
Each source keeps its decoder reference chain and a short history of sampled
JPEG frames. The conversation engine attaches the newest frames to the model
prompt; nothing is stored beyond the connection.
"""

import asyncio
import base64
import io
import struct
import time
from collections import deque

from PIL import Image, ImageOps

_FRAME_BYTES = 1024 * 1024
_SCREEN_PCM = 8 * 32000
_VIDEO = {5: "camera", 6: "screen"}
_LABELS = {"camera": "摄像头", "screen": "共享屏幕", "image": "发来的图片"}
CODECS = ("vp9", "vp8", "h264")
MAX_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 4096 * 2160
HISTORY = 8  # sampled frames kept per source


class MediaError(ValueError):
    pass


def _check(value):
    if not value:
        raise MediaError()


def _int(value, low, high):
    _check(type(value) is int and low <= value <= high)
    return value


def available_codecs():
    try:
        import av
    except ImportError:
        return []
    return [name for name in CODECS if name in av.codecs_available]


def normalize_frame(image: bytes, *, attachment_format: str | None = None, side=1024) -> bytes:
    """Decode one bounded still image, strip all metadata and return re-encoded JPEG pixels."""
    if attachment_format is not None and attachment_format not in ("JPEG", "PNG", "GIF", "WEBP"):
        raise MediaError()
    formats = (attachment_format,) if attachment_format else ("JPEG", "PNG", "WEBP")
    max_size = 8 * 1024 * 1024 if attachment_format else MAX_BYTES
    if not isinstance(image, bytes) or not 0 < len(image) <= max_size:
        raise MediaError()
    try:
        with Image.open(io.BytesIO(image), formats=formats) as frame:
            if max(frame.size) > 4096 or min(frame.size) < 16 or frame.width * frame.height > MAX_PIXELS:
                raise MediaError()
            if getattr(frame, "is_animated", False):
                frame.seek(0)
            frame.thumbnail((side, side), Image.Resampling.LANCZOS)
            pixels = ImageOps.exif_transpose(frame)
            if pixels.has_transparency_data:
                rgba = pixels.convert("RGBA")
                pixels = Image.new("RGB", rgba.size, "white")
                pixels.paste(rgba, mask=rgba.getchannel("A"))
            else:
                pixels = pixels.convert("RGB")
            output = io.BytesIO()
            pixels.info.clear()
            pixels.save(output, format="JPEG", quality=88)
            return output.getvalue()
    except MediaError:
        raise
    except Exception:
        # Malformed EXIF, text chunks and metadata can also fail outside the image decoder.
        raise MediaError() from None


def _negotiate(frame):
    supported = available_codecs()
    if not supported:
        raise ImportError("no video decoder")
    profile = frame.get("profile", "standard")
    _check(profile in ("standard", "low"))
    bitrate, side = (450, 640) if profile == "low" else (1200, 960)
    video = frame["video"]
    _check(isinstance(video, dict) and not video.get("screen_stream"))
    stream = video["stream"]
    _check(isinstance(stream, dict))
    wanted = stream["codecs"]
    _check(isinstance(wanted, list) and wanted and all(isinstance(c, str) for c in wanted))
    codec = next((c for c in wanted if c in supported), None)
    _check(codec)
    quality = video.get("jpeg_quality", 0.75)
    _check(type(quality) in (int, float) and 0.1 <= quality <= 1)
    return {
        "stream": {
            "codec": codec,
            "fps": _int(stream.get("fps", 30), 1, 30),
            "bitrate_kbps": min(bitrate, _int(stream.get("bitrate_kbps", bitrate), 16, 4000)),
            "keyframe_interval_ms": _int(stream.get("keyframe_interval_ms", 60000), 1000, 60000),
            "max_long_side": min(side, _int(stream.get("max_long_side", side), 128, 1920)),
        },
        "max_long_side": _int(video.get("max_long_side", 512), 128, 1920),
        "jpeg_quality": quality,
        "interval_ms": _int(video.get("interval_ms", 1000), 200, 5000),
    }


def _jpeg(image, quality=85):
    output = io.BytesIO()
    image.save(output, "JPEG", quality=quality)
    return output.getvalue()


class _Video:
    """One reference chain per source. Decode every packet, sample by capture time."""

    def __init__(self, options):
        self.options = options
        self.codec = options["stream"]["codec"]
        self.decoder = self.sampled = self.last_pts = None
        self.partial = None
        self.times = deque()
        self.frames = deque(maxlen=HISTORY)  # (capture pts, wall time, jpeg)

    @property
    def frame(self):
        return self.frames[-1][2] if self.frames else None

    def push(self, pts, flags, payload):
        _check(payload and not flags & ~7)
        key, more, continuation = bool(flags & 1), bool(flags & 2), bool(flags & 4)
        previous, self.partial = self.partial, None
        if continuation:
            _check(previous and previous[0] == pts)
            _, key, buf = previous
        else:
            buf = bytearray()
        _check(len(buf) + len(payload) <= _FRAME_BYTES)
        buf.extend(payload)
        if more:
            self.partial = pts, key, buf
            return False
        _check(self.last_pts is None or pts > self.last_pts)
        stream = self.options["stream"]
        now = time.monotonic()
        while self.times and self.times[0] <= now - 1:
            self.times.popleft()
        _check(len(self.times) < stream["fps"] * 2 + 2)
        self.times.append(now)
        if self.codec == "vp8":
            _check(len(buf) >= 3 and key == (not buf[0] & 1))
            if key:
                # Inspect the keyframe header before libav allocates any frame buffers.
                _check(len(buf) >= 10 and buf[3:6] == b"\x9d\x01\x2a")
                size = struct.unpack_from("<HH", buf, 6)
                _check(all(16 <= (x & 0x3FFF) <= stream["max_long_side"] for x in size))
        _check(key or self.decoder is not None)
        import av

        if not self.decoder:
            self.decoder = av.CodecContext.create(self.codec, "r")
            self.decoder.thread_count = 1
        try:
            decoded = self.decoder.decode(av.Packet(bytes(buf)))
        except av.FFmpegError:
            self.decoder = None
            raise MediaError() from None
        self.last_pts = pts
        if not decoded or (self.sampled is not None and pts - self.sampled < self.options["interval_ms"] * 16):
            return False
        picture = decoded[-1]
        if max(picture.width, picture.height) > max(stream["max_long_side"], 1920) or min(picture.width, picture.height) < 16:
            self.decoder = None
            raise MediaError()
        image = picture.to_image()
        image.thumbnail((self.options["max_long_side"],) * 2)
        self.frames.append((pts, now, _jpeg(image, round(self.options["jpeg_quality"] * 100))))
        self.sampled = pts
        return True


def _pictures(item):
    _check(item["type"] == "message" and item["role"] == "user" and isinstance(item["content"], list))
    pictures = []
    for part in item["content"]:
        _check(isinstance(part, dict) and part["type"] in ("input_image", "input_text"))
        if part["type"] == "input_text":
            continue
        _check(len(pictures) < 4)
        url = part["image_url"]
        if isinstance(url, dict):
            url = url["url"]
        _check(isinstance(url, str) and len(url) <= 12 * 1024 * 1024)
        head, _, body = url.partition(",")
        formats = {"data:image/" + name + ";base64": name.upper() for name in ("jpeg", "png", "gif", "webp")}
        _check(head in formats)
        raw = base64.b64decode(body, validate=True)
        pictures.append(normalize_frame(raw, attachment_format=formats[head]))
    _check(pictures)
    return pictures


class LiveMedia:
    """One gateway session. No frames, screen audio or decoder history cross reconnects."""

    def __init__(self):
        self.revision = 0
        self._closed = False
        self._streams = {}
        self._options = None
        self._focus = "auto"
        self._pictures = []
        self._audio = None
        self._audio_end = 0

    @property
    def has_frames(self):
        return bool(self._pictures or any(stream.frame for stream in self._streams.values()))

    @property
    def sources(self):
        return [name for name, stream in self._streams.items() if stream.frame]

    def clear_pictures(self):
        if self._pictures:
            self._pictures = []
            self.revision += 1

    def _state(self, frame):
        source, enabled = frame["source"], frame["enabled"]
        _check(source in _VIDEO.values() and type(enabled) is bool)
        _check(source == "screen" or "audio" not in frame)
        audio = frame.get("audio", False)
        _check(type(audio) is bool and (not enabled or self._options))
        if source == "screen":
            self._audio = bytearray() if enabled and audio else None
            self._audio_end = 0
        if enabled:
            self._streams.setdefault(source, _Video(self._options))
        else:
            self._streams.pop(source, None)
        self.revision += 1

    def _screen_audio(self, frame):
        _check(self._audio is not None and 9 < len(frame) <= 16009)
        pts = struct.unpack_from("<Q", frame, 1)[0]
        payload = frame[9:]
        _check(pts >= self._audio_end and not len(payload) % 2 and not payload.startswith(b"MLD1"))
        if pts > self._audio_end + 8000:
            self._audio.clear()
        self._audio.extend(payload)
        del self._audio[:-_SCREEN_PCM]
        self._audio_end = pts + len(payload) // 2

    async def handle(self, frame: dict | bytes) -> list[dict]:
        try:
            _check(not self._closed)
            if isinstance(frame, bytes):
                _check(frame)
                if frame[0] == 7:
                    self._screen_audio(frame)
                    return []
                _check(10 < len(frame) <= _FRAME_BYTES + 10)
                tag, pts, flags = struct.unpack_from("<BQB", frame)
                stream = self._streams[_VIDEO[tag]]
                if await asyncio.to_thread(stream.push, pts, flags, frame[10:]):
                    if not self._closed:
                        self._pictures = []
                        self.revision += 1
                return []
            action = frame["action"]
            if action == "media.configure":
                options = await asyncio.to_thread(_negotiate, frame)
                _check(not self._closed)
                self._options = options
                self._streams = {key: _Video(options) for key in self._streams}
                data = {"error": "", "video": options, "available": {"video_codecs": available_codecs()}}
                return [{"action": "media.configured", "data": data}]
            if action == "video.state":
                self._state(frame)
            elif action == "video.stream_focus":
                _check(frame["source"] in ("camera", "screen", "auto"))
                self._focus = frame["source"]
                self.revision += 1
            elif action == "conversation.item.create":
                pictures = await asyncio.to_thread(_pictures, frame["item"])
                _check(not self._closed)
                self._pictures = pictures
                self.revision += 1
            else:
                raise MediaError()
            return []
        except ImportError:
            # Let clients renegotiate audio only when the optional video decoder is absent.
            issue = {"code": "unsupported_control", "message": "本机未安装视频解码器，可继续使用语音和图片。"}
            return [{"action": "error", "data": {"error": issue}}]
        except (ValueError, KeyError, TypeError, OSError):
            issue = {"code": "invalid_public_request", "message": "媒体格式、画面状态或编码参数无效。"}
            return [{"action": "error", "data": {"error": issue}}]

    def _selected(self):
        order = ("camera", "screen") if self._focus == "auto" else (self._focus,)
        for source in order:
            stream = self._streams.get(source)
            if stream and stream.frame:
                return source, stream
        return "", None

    def latest(self, history=1):
        """Newest frames for the prompt: ([jpeg, ...] oldest first, human label of the source)."""
        if self._pictures:
            return list(self._pictures), _LABELS["image"]
        source, stream = self._selected()
        if not stream:
            return [], ""
        frames = [jpeg for _, _, jpeg in list(stream.frames)[-history:]]
        other = next((s for name, s in self._streams.items() if name != source and s.frame), None)
        label = _LABELS[source]
        if other is not None and self._focus == "auto":
            # Both sources are live: show both, the focused one last.
            frames = [other.frame] + frames
            label = "摄像头和共享屏幕（第一张是" + (_LABELS["screen"] if source == "camera" else _LABELS["camera"]) + "）"
        return frames, label

    def screen_audio(self):
        """Recent screen sound as 16 kHz PCM16, or b'' when there is none worth transcribing."""
        samples = bytes(self._audio) if self._audio else b""
        return samples if len(samples) >= 16000 and any(samples) else b""

    def close(self):
        self._closed = True
        self._streams.clear()
        self._pictures = []
        self._audio = None
