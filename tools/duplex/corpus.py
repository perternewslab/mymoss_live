"""Synthetic speech for the paired evaluation.

Utterances are rendered once with Microsoft neural voices through the public
edge-tts endpoint, trimmed to the voiced region and cached as 16 kHz mono PCM16
under data/duplex/corpus. Only the fixed test sentences below leave the machine.
The voices are unrelated to either system under test, so neither side hears
speech from its own synthesizer.

    python -m tools.duplex.corpus            # render everything that is missing
"""

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data" / "duplex"
CACHE = ROOT / "corpus"
RATE = 16000

VOICES = {
    "zh-f": "zh-CN-XiaoxiaoNeural",
    "zh-m": "zh-CN-YunxiNeural",
    "zh-f2": "zh-CN-XiaoyiNeural",
    "zh-m2": "zh-CN-YunjianNeural",
    "en-f": "en-US-AriaNeural",
    "en-m": "en-US-GuyNeural",
    "en-f2": "en-GB-SoniaNeural",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
    "de": "de-DE-KatjaNeural",
    "fr": "fr-FR-DeniseNeural",
    "es": "es-ES-ElviraNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "it": "it-IT-ElsaNeural",
    "pt": "pt-BR-FranciscaNeural",
    "tr": "tr-TR-EmelNeural",
    "el": "el-GR-AthinaNeural",
    "id": "id-ID-GadisNeural",
    "ms": "ms-MY-YasminNeural",
}


def _key(voice, text, rate):
    return hashlib.sha256(f"edge-v1|{voice}|{rate}|{text}".encode()).hexdigest()[:24]


def path_for(voice, text, rate="+0%"):
    return CACHE / (_key(voice, text, rate) + ".pcm")


def _trim(samples, threshold=260, pad=480):
    """Keep the voiced region plus 30 ms so onsets and offsets are well defined."""
    frame = 160
    usable = len(samples) // frame * frame
    energy = np.sqrt((samples[:usable].astype(np.float64).reshape(-1, frame) ** 2).mean(axis=1))
    voiced = np.flatnonzero(energy >= threshold)
    if not len(voiced):
        raise ValueError("No speech in synthesized audio")
    start = max(0, voiced[0] * frame - pad)
    end = min(len(samples), (voiced[-1] + 1) * frame + pad)
    return samples[start:end]


async def _render(voice, text, rate):
    path = path_for(voice, text, rate)
    if path.exists():
        return path
    import edge_tts  # only needed when a clip is missing

    CACHE.mkdir(parents=True, exist_ok=True)
    media = bytearray()
    for attempt in range(4):
        try:
            media.clear()
            async for part in edge_tts.Communicate(text, VOICES[voice], rate=rate).stream():
                if part["type"] == "audio":
                    media.extend(part["data"])
            if media:
                break
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(1.5 * (attempt + 1))
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(RATE), "pipe:1"],
        input=bytes(media),
        capture_output=True,
        check=True,
    ).stdout
    samples = _trim(np.frombuffer(pcm, dtype="<i2"))
    # Normalize every clip to the same speech level so thresholds mean the same thing everywhere.
    rms = float(np.sqrt((samples.astype(np.float64) ** 2).mean()))
    scaled = np.clip(samples.astype(np.float64) * min(4.0, 2600 / max(rms, 1)), -32000, 32000)
    path.write_bytes(np.rint(scaled).astype("<i2").tobytes())
    (CACHE / "index.jsonl").open("a", encoding="utf-8").write(
        json.dumps({"file": path.name, "voice": voice, "rate": rate, "text": text}, ensure_ascii=False) + "\n"
    )
    return path


def speech(voice, text, rate="+0%"):
    """Cached PCM for one sentence. Renders on first use."""
    path = path_for(voice, text, rate)
    if not path.exists():
        asyncio.run(_render(voice, text, rate))
    return path.read_bytes()


async def prepare(items):
    """Render many (voice, text[, rate]) items with bounded concurrency."""
    gate = asyncio.Semaphore(4)

    async def one(item):
        async with gate:
            await _render(item[0], item[1], item[2] if len(item) > 2 else "+0%")

    await asyncio.gather(*(one(item) for item in items))


def silence(seconds):
    return bytes(round(seconds * RATE) * 2)


def join(*parts):
    return b"".join(parts)


def add_noise(pcm, snr_db, seed=7, kind="white"):
    """Additive noise at a whole-utterance signal-to-noise ratio."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x))
    if kind == "pink":
        spectrum = np.fft.rfft(noise)
        spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
        noise = np.fft.irfft(spectrum, len(x))
    noise *= np.linalg.norm(x) / max(np.linalg.norm(noise), 1e-9) * 10 ** (-snr_db / 20)
    y = x + noise
    y *= min(1.0, 32000 / max(np.abs(y).max(), 1))
    return np.rint(y).astype("<i2").tobytes()


def mix(primary, secondary, offset_s=0.0, gain_db=-6.0):
    """Overlay another talker (for side-talk and babble tests)."""
    a = np.frombuffer(primary, dtype="<i2").astype(np.float64)
    b = np.frombuffer(secondary, dtype="<i2").astype(np.float64) * 10 ** (gain_db / 20)
    start = round(offset_s * RATE)
    out = np.zeros(max(len(a), start + len(b)))
    out[: len(a)] += a
    out[start : start + len(b)] += b
    out *= min(1.0, 32000 / max(np.abs(out).max(), 1))
    return np.rint(out).astype("<i2").tobytes()


def duration(pcm):
    return len(pcm) / (2 * RATE)


if __name__ == "__main__":
    from tools.duplex import scenarios

    wanted = sorted(set(scenarios.required_speech()))
    asyncio.run(prepare(wanted))
    total = sum(duration(path_for(*item).read_bytes()) for item in wanted)
    print(f"{len(wanted)} clips, {total:.1f} s of speech in {CACHE}")
