"""Optional installed Windows voices. All rendering goes into anonymous memory streams."""

import math
import os
from functools import cache

DEFAULT = "local-melo"
NAMES = {"Huihui": "zh", "Hanhan": "zh", "David": "en", "Zira": "en"}


@cache
def inventory():
    if os.name != "nt":
        return {}
    try:
        import pythoncom
        from win32com.client import Dispatch
    except ImportError:
        return {}
    pythoncom.CoInitialize()
    try:
        tokens = Dispatch("SAPI.SpVoice").GetVoices()
        found = {}
        for token in tokens:
            for name in NAMES:
                if token.GetDescription().startswith(f"Microsoft {name} Desktop"):
                    found["local-" + name.lower()] = name
        return found
    except pythoncom.com_error:
        return {}
    finally:
        token = tokens = None
        pythoncom.CoUninitialize()


def voices():
    return [{"id": DEFAULT, "name": "小芽", "language": "zh/en"}] + [
        {"id": key, "name": name, "language": NAMES[name]} for key, name in inventory().items()
    ]


def speak(key, text, speed):
    import numpy as np
    import pythoncom
    import soxr
    from win32com.client import Dispatch

    name = inventory()[key]
    pythoncom.CoInitialize()
    try:
        voice = Dispatch("SAPI.SpVoice")
        voice.Voice = next(
            t for t in voice.GetVoices() if t.GetDescription().startswith(f"Microsoft {name} Desktop")
        )
        out = Dispatch("SAPI.SpMemoryStream")
        out.Format.Type = 18  # 16 kHz, PCM16, mono
        voice.AllowAudioOutputFormatChangesOnNextSet = False
        voice.AudioOutputStream = out
        voice.Rate = round(6 * math.log2(speed))
        voice.Speak(text, 16)  # SVSFIsNotXML, including speech supplied by the client
        pcm = bytes(out.GetData())
    finally:
        voice = out = None
        pythoncom.CoUninitialize()
    if not pcm:
        return b""
    samples = np.frombuffer(pcm, dtype="<i2")
    active = np.flatnonzero(np.abs(samples.astype(np.int32)) > 60)
    if not len(active):
        return b""
    samples = samples[max(0, active[0] - 240) : active[-1] + 1400]
    return soxr.resample(samples, 16000, 48000).astype("<i2").tobytes()
