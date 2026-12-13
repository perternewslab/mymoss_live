"""Offline speech for live calls. Load the optional native libraries only on first use."""

import os
import re
from functools import cache
from importlib.util import find_spec
from threading import Lock

from .config import ROOT

BASE = ROOT / "data" / "local-audio"
ASR = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
TTS = "vits-melo-tts-zh_en"
VAD = "silero_vad.onnx"
FILES = {
    ASR: ("model.int8.onnx", "tokens.txt"),
    TTS: ("model.onnx", "lexicon.txt", "tokens.txt", "number.fst", "new_heteronym.fst"),
}
_asr_lock, _tts_lock, _warm_lock = Lock(), Lock(), Lock()


def configured() -> bool:
    """No imports, model loading or network requests during a capability check."""
    return (
        (BASE / VAD).is_file()
        and all((BASE / model / name).is_file() for model, files in FILES.items() for name in files)
        and all(find_spec(module) for module in ("sherpa_onnx", "onnxruntime", "numpy", "soxr"))
    )


@cache
def _recognizer():
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(BASE / ASR / "model.int8.onnx"),
        tokens=str(BASE / ASR / "tokens.txt"),
        num_threads=min(4, os.cpu_count() or 1),
        language="auto",
        use_itn=True,
    )


def transcribe(pcm: bytes) -> str:
    """Recognize a single utterance of mono 16 kHz signed little-endian PCM16."""
    import numpy as np

    if not pcm:
        return ""
    if len(pcm) % 2 or len(pcm) > 60 * 32000:
        raise ValueError("Invalid speech segment")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) < 1280 or not samples.any():
        return ""
    with _asr_lock:
        recognizer = _recognizer()
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()


@cache
def _voice():
    import sherpa_onnx

    path = BASE / TTS
    model = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=str(path / "model.onnx"), lexicon=str(path / "lexicon.txt"), tokens=str(path / "tokens.txt")
    )
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=model, num_threads=min(8, os.cpu_count() or 1)),
        rule_fsts=",".join(str(path / name) for name in ("number.fst", "new_heteronym.fst")),
    )
    if not config.validate():
        raise RuntimeError("Invalid local TTS configuration")
    return sherpa_onnx.OfflineTts(config)


def _spoken(text: str) -> str:
    # Melo drops unrecognized operators. Give common school formulas a spoken form.
    chinese = re.search(r"[\u4e00-\u9fff]", text) or not re.search("[a-zA-Z]{2}", text)
    operators = {
        "²": "的平方" if chinese else " squared ",
        "³": "的立方" if chinese else " cubed ",
        "+": "加" if chinese else " plus ",
        "−": "减" if chinese else " minus ",
        "=": "等于" if chinese else " equals ",
        "×": "乘以" if chinese else " times ",
        "÷": "除以" if chinese else " divided by ",
        "^": "的幂次为" if chinese else " to the power ",
    }
    text = re.sub(r"\^([23])(?![\d.])", lambda m: "²" if m[1] == "2" else "³", text)
    text = re.sub(r"(?<=\w)\s*-\s*(?=\d)", "−", text)
    text = text.translate(str.maketrans("＋－＝", "+−=")).translate(str.maketrans(operators))
    text = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff，。！？,.!?' ]", " ", text)
    return text.strip() if re.search(r"[a-zA-Z0-9\u4e00-\u9fff]", text) else ""


def synthesize(text: str, *, speed=1.0) -> bytes:
    """Render a short phrase as mono 48 kHz little-endian PCM16, matching the browser player."""
    import numpy as np
    import soxr

    if len(text) > 256:
        raise ValueError("Split speech into shorter phrases")
    phrase = _spoken(text)
    if not phrase:
        return b""
    with _tts_lock:
        audio = _voice().generate(phrase, speed=speed)
    if not len(audio.samples):
        raise RuntimeError("No speech generated")
    samples = soxr.resample(audio.samples, audio.sample_rate, 48000)
    # Melo starts each phrase with a quiet lead-in, and its gain varies substantially.
    # Keep 12 ms before onset for soft consonants and fade the last 4 ms to avoid clicks.
    amplitude = np.abs(samples)
    peak = float(amplitude.max())
    if not 0.001 < peak < float("inf"):
        raise RuntimeError("Invalid speech signal")
    first = int(np.argmax(amplitude > 0.0006))
    samples = samples[max(0, first - 576) :]
    rms = np.sqrt(np.mean(samples**2))
    samples *= min(4.0, 0.07 / rms, 0.9 / peak)
    fade = min(192, len(samples))
    samples[-fade:] *= np.linspace(1, 0, fade)
    return (samples * 32767).astype("<i2").tobytes()


@cache
def _vad_model():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    return ort.InferenceSession(str(BASE / VAD), sess_options=options, providers=["CPUExecutionProvider"])


def create_vad():
    """Silero's 512-sample export shares weights, never recurrent state, across calls."""
    import numpy as np

    model = _vad_model()
    h = np.zeros((2, 1, 64), np.float32)
    c = np.zeros_like(h)

    def probability(frame: bytes) -> float:
        nonlocal h, c
        if len(frame) != 1024:
            raise ValueError("VAD needs 512 samples of mono 16 kHz PCM16")
        x = np.frombuffer(frame, dtype="<i2").astype(np.float32).reshape(1, 512) / 32768.0
        prob, h, c = model.run(None, {"x": x, "h": h, "c": c})
        return float(prob[0, 0])

    return probability


@cache
def _prime():
    import numpy as np
    import soxr

    create_vad()(bytes(1024))
    voice = np.frombuffer(synthesize("你好。"), dtype="<i2")
    transcribe(soxr.resample(voice, 48000, 16000).tobytes())


def warmup():
    """Call on a worker before starting capture. Concurrent warmups run only once."""
    with _warm_lock:
        if not configured():
            raise RuntimeError("Local audio packages or models missing")
        _prime()
