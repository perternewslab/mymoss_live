"""Generated media only. Run python -m tests.test_live_media --gpu for the offline model replay."""

import asyncio
import base64
import io
import struct
import sys
import unittest
from fractions import Fraction
from importlib.util import find_spec
from unittest.mock import patch

from PIL import Image

from server import live_media as media


def _image(color="red", fmt="PNG"):
    body = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(body, format=fmt)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(body.getvalue()).decode()


def _item(*urls):
    return {
        "action": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": url} for url in urls],
        },
    }


def _configure(codecs=("vp9", "vp8"), **overrides):
    return {"action": "media.configure", "video": {"stream": {"codecs": list(codecs)}, **overrides}}


def _state(source="camera", enabled=True, **options):
    return {"action": "video.state", "source": source, "enabled": enabled, **options}


def _video(color):
    import av

    encoder = av.CodecContext.create("libvpx", "w")
    encoder.width, encoder.height = 320, 240
    encoder.time_base = Fraction(1, 30)
    encoder.pix_fmt = "yuv420p"
    encoder.thread_count = 1
    encoder.options = {"deadline": "realtime", "lag-in-frames": "0"}
    packets = []
    for i in range(3):
        image = av.VideoFrame.from_image(Image.new("RGB", (320, 240), color))
        image.pts = i
        packets.extend(encoder.encode(image))
    packets.extend(encoder.encode())
    return [bytes(p) for p in packets]


def _packet(tag, samples, flags, body):
    return struct.pack("<BQB", tag, samples, flags) + body


def _screen_audio(pts, samples):
    return struct.pack("<BQ", 7, pts) + samples


class ImageCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = media.LiveMedia()
        self.addCleanup(self.session.close)
        self.vision = self.enterContext(patch.object(media.local_vision, "describe", return_value="YES"))

    async def invalid(self, frame):
        result = await self.session.handle(frame)
        self.assertEqual(result[0]["action"], "error")
        self.assertEqual(result[0]["data"]["error"]["code"], "invalid_public_request")

    async def test_optional_decoder_failure_still_allows_stills(self):
        with patch.dict(sys.modules, {"av": None}):
            result = await self.session.handle(_configure())
        self.assertEqual(result[0]["data"]["error"]["code"], "unsupported_control")
        await self.invalid(_state())
        self.assertEqual(await self.session.handle(_item(_image())), [])
        self.assertEqual(await self.session.context("颜色？"), "YES")

    async def test_stills_never_receive_a_path_and_reject_bad_mime(self):
        await self.invalid(_item("file:///private"))
        await self.invalid(_item("https://example.invalid"))
        await self.invalid(_item(_image().replace("/png", "/jpeg")))
        await self.invalid(_item(*[_image()] * 5))
        await self.invalid(_item("data:image/gif;base64,%%%"))
        wrong_role = _item(_image())
        wrong_role["item"]["role"] = "assistant"
        await self.invalid(wrong_role)
        self.assertFalse(self.session.has_frames)
        self.assertEqual(await self.session.context("看到了什么？"), "")
        self.vision.assert_not_called()

    async def test_attachments_replaced_atomically_and_deleted(self):
        self.assertEqual(await self.session.handle(_item(_image(), _image("blue", "GIF"))), [])
        self.assertEqual(self.session.revision, 1)
        await self.invalid(_item(_image(), "invalid"))
        self.assertEqual(self.session.revision, 1)
        self.assertEqual(await self.session.context("颜色？"), "YES")
        with Image.open(io.BytesIO(self.vision.call_args.args[0])) as image:
            self.assertGreater(image.getpixel((256, 256))[0], 200)
            self.assertGreater(image.getpixel((768, 256))[2], 200)
        self.session.clear_pictures()
        self.assertFalse(self.session.has_frames)
        self.assertEqual(await self.session.context("颜色？"), "")

    async def test_close_cancels_pending_visual_result(self):
        await self.session.handle(_item(_image()))
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(*args):
            started.set()
            await release.wait()
            return "stale result"

        self.vision.side_effect = delayed
        query = asyncio.create_task(self.session.context("描述画面"))
        await asyncio.wait_for(started.wait(), 2)
        self.session.close()
        release.set()
        self.assertEqual(await query, "")
        self.assertFalse(self.session.has_frames)
        await self.invalid(_item(_image()))


@unittest.skipUnless(find_spec("av"), "Install requirements-vision.txt to exercise VP8")
class VideoCase(unittest.IsolatedAsyncioTestCase):
    setUp = ImageCase.setUp
    invalid = ImageCase.invalid

    async def test_negotiate_and_validate_before_decode(self):
        await self.invalid(_state())
        await self.invalid(_configure(("h264",)))
        await self.invalid(_configure(interval_ms=99))
        await self.invalid(_configure(jpeg_quality=True))
        frame = _configure()
        frame["video"]["stream"].update(bitrate_kbps=4000, max_long_side=1920)
        config = (await self.session.handle(frame))[0]["data"]
        self.assertEqual(config["video"]["stream"]["codec"], "vp8")
        self.assertEqual(config["video"]["stream"]["bitrate_kbps"], 1200)
        self.assertEqual(config["video"]["stream"]["max_long_side"], 960)
        await self.invalid(_state(audio=True))
        self.assertEqual(await self.session.handle(_state()), [])
        frame = _video("red")[0]
        await self.invalid(_packet(5, 0, 1, frame[:6] + b"\xff\xff" + frame[8:]))
        await self.invalid(_packet(5, 0, 4, frame))
        await self.invalid(_packet(5, 0, 8, frame))
        await self.invalid(_packet(5, 0, 0, frame))
        await self.invalid(_packet(6, 0, 1, frame))
        await self.invalid(_screen_audio(0, bytes(640)))
        self.assertFalse(self.session.has_frames)

    async def test_fragmentation_and_sample_clock(self):
        await self.session.handle(_configure(interval_ms=500))
        await self.session.handle(_state())
        first, second, third = _video("red")
        self.assertEqual(await self.session.handle(_packet(5, 10, 3, first[:12])), [])
        self.assertEqual(await self.session.handle(_packet(5, 10, 6, first[12:30])), [])
        self.assertFalse(self.session.has_frames)
        self.assertEqual(await self.session.handle(_packet(5, 10, 4, first[30:])), [])
        self.assertTrue(self.session.has_frames)
        self.assertEqual(self.session.revision, 1)
        self.assertEqual(await self.session.handle(_packet(5, 2010, 0, second)), [])
        self.assertEqual(self.session.revision, 1)
        self.assertEqual(await self.session.handle(_packet(5, 8010, 0, third)), [])
        self.assertEqual(self.session.revision, 2)
        await self.invalid(_packet(5, 8000, 0, third))
        await self.session.handle(_state(enabled=False))
        self.assertFalse(self.session.has_frames)
        await self.session.handle(_state())
        await self.invalid(_packet(5, 0, 0, second))

    async def test_focus_camera_screen_and_audio_are_independent(self):
        await self.session.handle(_configure())
        self.assertEqual(await self.session.handle(_state("camera")), [])
        self.assertEqual(await self.session.handle(_state("screen", audio=True)), [])
        self.assertEqual(await self.session.handle(_packet(5, 0, 1, _video("red")[0])), [])
        self.assertEqual(await self.session.handle(_packet(6, 0, 1, _video("blue")[0])), [])
        await self.invalid(_screen_audio(0, b"MLD1"))
        await self.invalid(_screen_audio(0, b"\x00"))
        audio = b"\x03\x01" * 3200
        self.assertEqual(await self.session.handle(_screen_audio(0, audio)), [])
        self.assertEqual(await self.session.context("什么颜色？"), "YES")
        with Image.open(io.BytesIO(self.vision.call_args.args[0])) as image:
            self.assertGreater(image.getpixel((10, 10))[0], 200)
        await self.session.handle({"action": "video.stream_focus", "source": "screen"})
        with patch.object(media.local_audio, "transcribe", return_value="录音资料") as transcribe:
            self.assertIn("录音资料", await self.session.context("什么颜色？"))
            transcribe.assert_called_once_with(audio)
        with Image.open(io.BytesIO(self.vision.call_args.args[0])) as image:
            self.assertGreater(image.getpixel((10, 10))[2], 200)
        await self.session.handle(_state("screen", False))
        self.assertEqual(await self.session.context("什么颜色？"), "")
        await self.invalid(_screen_audio(3200, audio))


async def _gpu():
    """Exercise real video decoding, screen-audio ASR and vision on four fixed synthetic inputs."""
    import numpy as np
    import soxr

    session = media.LiveMedia()
    try:
        config = await session.handle(_configure())
        assert config[0]["action"] == "media.configured"
        assert not await session.handle(_state())
        assert not await session.handle(_packet(5, 0, 1, _video("red")[0]))
        watch = "只根据画面判断以下条件是否成立。确定成立时只回答 YES，否则只回答 NO。条件：画面是"
        for color, expected in (("红色", "YES"), ("蓝色", "NO")):
            answer = await session.context(watch + color)
            print("合成红色画面", color, answer)
            assert answer.upper().startswith(expected)
        assert not await session.handle(_state("screen", audio=True))
        assert not await session.handle(_packet(6, 0, 1, _video("blue")[0]))
        assert not await session.handle({"action": "video.stream_focus", "source": "screen"})
        voice = media.local_audio.synthesize("今天我们讨论直角三角形。")
        pcm = soxr.resample(np.frombuffer(voice, dtype="<i2"), 48000, 16000).astype("<i2").tobytes()
        for offset in range(0, len(pcm), 640):
            assert not await session.handle(_screen_audio(offset // 2, pcm[offset : offset + 640]))
        answer = await session.context("画面是什么颜色？")
        print("合成屏幕和声音", answer)
        assert "蓝" in answer and "直角三角形" in answer
        assert not await session.handle(_item(_image("orange"), _image("purple")))
        answer = await session.context("左右两边各是什么颜色？")
        print("合成双图", answer)
        assert "橙" in answer and "紫" in answer
    finally:
        session.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu"]:
        asyncio.run(_gpu())
    else:
        unittest.main()
