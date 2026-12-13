"""Audio wire formats negotiated by ``media.configure``.

Downlink: PCM16 at 48/24/16 kHz, Opus (48 kHz, 20 ms packets in an ``MLD1``
packet table) or constant-bitrate MP3 frames. Uplink: PCM16 at 16 kHz or Opus
packet tables. Compressed formats need PyAV; without it only PCM is offered.

An ``MLD1`` message is ``b"MLD1" | count (uint16 LE) | count lengths (uint16 BE) | packets``.
"""

import struct
from functools import cache

from .live_sessions import Invalid, check

ENGINE_RATE = 48000  # the synthesizer's native rate
MIC_RATE = 16000
MP3_RATES = (16000, 22050, 24000, 32000, 44100, 48000)
MP3_BITRATES = (8000, 16000, 24000, 32000, 40000, 48000, 56000, 64000, 80000, 96000, 112000, 128000, 160000,
                192000, 224000, 256000, 320000)  # fmt: skip


@cache
def _av_codecs():
    try:
        import av
    except ImportError:
        return frozenset()
    return frozenset(av.codecs_available)


def video_codecs():
    return [name for name in ("vp9", "vp8", "h264") if name in _av_codecs()]


def pack_table(packets):
    return b"MLD1" + struct.pack("<H", len(packets)) + b"".join(struct.pack(">H", len(p)) for p in packets) + b"".join(packets)


def unpack_table(payload):
    if len(payload) < 6 or payload[:4] != b"MLD1":
        raise ValueError("not an MLD1 packet table")
    (count,) = struct.unpack_from("<H", payload, 4)
    if count > 64 or len(payload) < 6 + 2 * count:
        raise ValueError("bad packet table")
    sizes = struct.unpack_from(f">{count}H", payload, 6)
    offset = 6 + 2 * count
    if offset + sum(sizes) != len(payload):
        raise ValueError("bad packet table")
    packets = []
    for size in sizes:
        packets.append(payload[offset : offset + size])
        offset += size
    return packets


class _Resampler:
    """Streaming mono PCM16 rate conversion. Falls back to block averaging without soxr."""

    def __init__(self, source, target):
        self.source, self.target = source, target
        self.stream = None
        if source != target:
            try:
                import soxr

                self.stream = soxr.ResampleStream(source, target, 1, dtype="int16")
            except ImportError:
                self.stream = None
        self.rest = b""

    def process(self, pcm, last=False):
        if self.source == self.target:
            return pcm
        import numpy as np

        if self.stream is not None:
            return self.stream.resample_chunk(np.frombuffer(pcm, dtype="<i2"), last=last).astype("<i2").tobytes()
        factor = self.source // self.target
        samples = np.frombuffer(self.rest + pcm, dtype="<i2")
        usable = len(samples) // factor * factor
        self.rest = samples[usable:].tobytes()
        return samples[:usable].reshape(-1, factor).mean(axis=1).astype("<i2").tobytes()


class _Encoder:
    """Opus or MP3 encoder for one reply."""

    def __init__(self, output):
        import av

        self.av = av
        self.output = output
        name = "libopus" if output.format == "opus" else "libmp3lame"
        self.codec = av.CodecContext.create(name, "w")
        self.codec.sample_rate = output.sample_rate
        self.codec.layout = "mono"
        self.codec.format = "s16" if output.format == "opus" else "s16p"
        self.codec.bit_rate = output.bitrate
        if output.format == "opus":
            self.codec.options = {"frame_duration": "20", "application": "voip", "vbr": "on"}
        self.codec.open()
        self.fifo = av.AudioFifo()
        self.resampler = _Resampler(ENGINE_RATE, output.sample_rate)
        self.pts = 0

    def _frames(self, pcm, flush=False):
        import numpy as np

        av = self.av
        if pcm:
            frame = av.AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2").reshape(1, -1), format=self.codec.format.name, layout="mono")
            frame.sample_rate = self.output.sample_rate
            frame.pts = self.pts
            self.pts += frame.samples
            self.fifo.write(frame)
        size = self.codec.frame_size or 960
        packets = []
        while self.fifo.samples >= size or (flush and self.fifo.samples):
            frame = self.fifo.read(min(size, self.fifo.samples))
            packets += [bytes(p) for p in self.codec.encode(frame)]
        if flush:
            packets += [bytes(p) for p in self.codec.encode(None)]
        return packets

    def encode(self, pcm48):
        packets = self._frames(self.resampler.process(pcm48))
        return pack_table(packets) if self.output.format == "opus" else b"".join(packets)

    def finish(self):
        packets = self._frames(self.resampler.process(b"", last=True), flush=True)
        if self.output.format == "opus":
            return pack_table(packets) if packets else b""
        return b"".join(packets)


class Output:
    """Downlink audio format of one connection, plus per-reply encoder state."""

    def __init__(self, format="pcm16", sample_rate=ENGINE_RATE, bitrate=None):
        self.format, self.sample_rate, self.bitrate = format, sample_rate, bitrate
        self.states = {}

    @staticmethod
    def available():
        formats = ["pcm16"]
        if "libopus" in _av_codecs():
            formats.append("opus")
        if "libmp3lame" in _av_codecs():
            formats.append("mp3")
        return formats

    @classmethod
    def parse(cls, spec):
        check(isinstance(spec, dict) and set(spec) <= {"format", "sample_rate", "bitrate"})
        kind = spec.get("format", "pcm16")
        check(kind in cls.available())
        rate, bitrate = spec.get("sample_rate"), spec.get("bitrate")
        check(rate is None or type(rate) is int)
        check(bitrate is None or type(bitrate) is int)
        if kind == "pcm16":
            rate = rate or ENGINE_RATE
            check(rate in (48000, 24000, 16000) and bitrate is None)
        elif kind == "opus":
            rate, bitrate = rate or 48000, bitrate or 32000
            check(rate == 48000 and 6000 <= bitrate <= 128000)
        else:
            rate, bitrate = rate or 16000, bitrate or 32000
            check(rate in MP3_RATES and bitrate in MP3_BITRATES)
            check(8000 <= bitrate <= 160000 if rate <= 24000 else 32000 <= bitrate <= 320000)
        return cls(kind, rate, bitrate)

    @property
    def standard(self):
        return self.format == "pcm16" and self.sample_rate == ENGINE_RATE

    def describe(self):
        info = {"format": self.format, "sample_rate": self.sample_rate, "channels": 1}
        if self.format == "pcm16":
            info["framing"] = "s16le"
        elif self.format == "opus":
            info.update(bitrate=self.bitrate, frame_ms=20, framing="mld1")
        else:
            info.update(bitrate=self.bitrate, framing="mpeg-frames")
        return info

    def begin(self, run):
        if len(self.states) > 8:
            self.states.pop(next(iter(self.states)))
        if self.format == "pcm16":
            self.states[run] = _Resampler(ENGINE_RATE, self.sample_rate)
        else:
            self.states[run] = _Encoder(self)

    def encode(self, run, pcm48):
        if self.standard:
            return pcm48
        state = self.states.get(run)
        if state is None:
            self.begin(run)
            state = self.states[run]
        return state.process(pcm48) if self.format == "pcm16" else state.encode(pcm48)

    def finish(self, run):
        """Trailing bytes that belong to the reply (MP3 only), sent without a context event."""
        state = self.states.pop(run, None)
        if state is None or self.format != "mp3":
            return b""
        return state.finish()


class Input:
    """Uplink microphone format. Returns 16 kHz mono PCM16 for the engine."""

    def __init__(self, format="pcm16", sample_rate=MIC_RATE, bitrate=None):
        self.format, self.sample_rate, self.bitrate = format, sample_rate, bitrate
        self.decoder = None
        self.resampler = None

    @staticmethod
    def available():
        return ["pcm16", "opus"] if {"libopus", "opus"} & _av_codecs() else ["pcm16"]

    @classmethod
    def parse(cls, spec):
        check(isinstance(spec, dict) and set(spec) <= {"format", "sample_rate", "bitrate"})
        kind = spec.get("format", "pcm16")
        check(kind in cls.available())
        rate, bitrate = spec.get("sample_rate"), spec.get("bitrate")
        if kind == "pcm16":
            check(rate in (None, MIC_RATE) and bitrate is None)
            return cls()
        check(rate in (None, 8000, 12000, 16000, 24000, 48000))
        check(bitrate is None or (type(bitrate) is int and 6000 <= bitrate <= 128000))
        return cls("opus", rate or MIC_RATE, bitrate or 24000)

    def describe(self):
        info = {"format": self.format, "sample_rate": self.sample_rate, "channels": 1}
        if self.format == "pcm16":
            info["framing"] = "s16le"
        else:
            info.update(bitrate=self.bitrate, frame_ms=20, framing="mld1")
        return info

    def decode(self, payload):
        # The declared format is advisory: every message is decoded by what it actually contains.
        if payload[:4] != b"MLD1":
            return bytes(payload)
        import av
        import numpy as np

        if self.decoder is None:
            self.decoder = av.CodecContext.create("libopus" if "libopus" in _av_codecs() else "opus", "r")
            self.decoder.sample_rate = 48000
            self.decoder.layout = "mono"
            self.resampler = _Resampler(48000, MIC_RATE)
        out = bytearray()
        for packet in unpack_table(bytes(payload)):
            if not packet:
                continue
            try:
                frames = self.decoder.decode(av.Packet(packet))
            except av.FFmpegError:
                raise ValueError("undecodable Opus packet") from None
            for frame in frames:
                samples = frame.to_ndarray()
                if samples.dtype != np.int16:
                    samples = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
                mono = samples.reshape(-1, frame.layout.nb_channels).mean(axis=1).astype("<i2") if samples.ndim > 1 and frame.format.is_planar is False else samples[0].astype("<i2")
                out.extend(self.resampler.process(mono.tobytes()))
        return bytes(out)


__all__ = ["Input", "Invalid", "Output", "pack_table", "unpack_table", "video_codecs"]
