"""Objective stand-ins for a listening test, measured on what each service really played.

    python -m tools.duplex.run local --only latency,reasoning --audio --out data/duplex/runs/local-voice
    python -m tools.voice_quality data/duplex/runs/local-voice data/duplex/runs/moss-voice --out data/voice-quality/result.json

The input is the audio that `tools.duplex.run --audio` saves: the assistant's
side of a call exactly as a listener heard it. Every reply is cut out and

  1. transcribed by the recognizer and compared with the text the service says
     it spoke (its final caption), as a character error rate: can every word
     be understood?
  2. rated by torchaudio's SQUIM estimators: a predicted mean opinion score
     (1 to 5) and predicted PESQ and STOI, which fall when speech is noisy,
     distorted or clipped;
  3. measured for loudness, and for how much loudness varies between replies.

Run it on the GPU host. It needs the recognizer process and downloads the SQUIM
weights from the PyTorch site on first use.

This is not a listening test. The estimators were trained on English speech
and judge how clean and intact a signal is. They say little about whether a
voice is natural, pleasant, expressive or fits the persona.
"""

import argparse
import asyncio
import json
import statistics
import wave
from pathlib import Path

import numpy as np
import soxr

from server.config import settings, speech_key
from server.engine.text import detect_language
from server.speech.client import Recognizer
from tools.duplex import corpus, scenarios
from tools.duplex.report import completer, squash

RATE = 48000
BLOCK = RATE // 50
ACTIVE_RMS = 150  # of 32768
GAP_S = 1.2  # a silence this long separates two replies
MIN_S, MAX_S = 1.5, 20.0


def replies(samples):
    """[(start, end)] in samples of each stretch of speech."""
    count = len(samples) // BLOCK
    blocks = samples[: count * BLOCK].astype(np.float32).reshape(count, BLOCK)
    active = np.sqrt((blocks**2).mean(axis=1)) >= ACTIVE_RMS
    spans, start, last = [], None, None
    for index, on in enumerate(active):
        if on:
            if start is None:
                start = index
            last = index
        elif start is not None and index - last > GAP_S * 50:
            spans.append((start * BLOCK, (last + 1) * BLOCK))
            start = None
    if start is not None:
        spans.append((start * BLOCK, (last + 1) * BLOCK))
    return [(a, b) for a, b in spans if MIN_S <= (b - a) / RATE <= MAX_S]


def spoken_texts(row):
    result = row.get("result") or {}
    complete = completer(row)
    return [complete(turn["reply"]) for turn in result.get("turns", []) if turn.get("reply")]


def infix_distance(needle, haystack):
    """Fewest edits that turn `needle` into some stretch of `haystack`."""
    row = [0] * (len(haystack) + 1)
    for i, x in enumerate(needle, 1):
        new = [i]
        for j, y in enumerate(haystack, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return min(row)


def error_rate(heard, texts):
    """Errors of one clip against the reply it belongs to.

    A long reply with a pause in it is cut into two clips, so a clip is compared with the stretch of the
    reply text it covers, and the reply it belongs to is the one where that works best.
    """
    heard = squash(heard)
    best = None
    for text in texts:
        if heard and squash(text):
            errors = infix_distance(heard, squash(text))
            if best is None or errors < best[3]:
                best = (errors / len(heard), text, len(heard), errors)
    return best


async def measure(folder, estimators, recognizer):
    import torch

    subjective, objective, reference = estimators
    rows = []
    for path in sorted(Path(folder).glob("*.wav")):
        record = path.with_suffix(".json")
        if not record.is_file():
            continue
        texts = spoken_texts(json.loads(record.read_text("utf-8")))
        if not texts:
            continue
        with wave.open(str(path), "rb") as handle:
            samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
        for start, end in replies(samples):
            clip = samples[start:end].astype(np.float32) / 32768
            narrow = soxr.resample(clip, RATE, 16000)
            with torch.no_grad():
                signal = torch.from_numpy(narrow[: 16000 * 10].copy()).unsqueeze(0)
                opinion = float(subjective(signal, reference)[0])
                stoi, pesq, _ = (float(value[0]) for value in objective(signal))
            heard = await recognizer.transcribe((np.clip(narrow, -1, 1) * 32767).astype("<i2").tobytes(), timeout=30)
            match = error_rate(heard, texts)
            if match is None or match[0] > 0.5:
                continue  # not one of the listed replies (for example a reply that was withdrawn)
            rows.append({
                "file": path.name,
                "seconds": round((end - start) / RATE, 2),
                "language": detect_language(match[1]),
                "mos": round(opinion, 3),
                "pesq": round(pesq, 3),
                "stoi": round(stoi, 3),
                "errors": match[3],
                "chars": match[2],
                "loudness_dbfs": round(20 * np.log10(max(1e-6, float(np.sqrt((clip**2).mean())))), 1),
                "text": match[1][:80],
                "heard": heard[:80],
            })  # fmt: skip
    return rows


def summarize(rows):
    def mean(values):
        values = list(values)
        return round(statistics.mean(values), 2) if values else None

    languages = sorted({row["language"] for row in rows})
    loud = [row["loudness_dbfs"] for row in rows]
    return {
        "replies": len(rows),
        "seconds": round(sum(row["seconds"] for row in rows), 1),
        "predicted_mos": {"all": mean(r["mos"] for r in rows), **{code: mean(r["mos"] for r in rows if r["language"] == code) for code in languages}},
        "predicted_pesq": mean(r["pesq"] for r in rows),
        "predicted_stoi": mean(r["stoi"] for r in rows),
        "char_error_rate_pct": round(100 * sum(r["errors"] for r in rows) / max(1, sum(r["chars"] for r in rows)), 2),
        "loudness_dbfs_mean": mean(loud),
        "loudness_dbfs_spread": round(statistics.pstdev(loud), 2) if loud else None,
    }


async def main(folders, out):
    import torch
    import torchaudio

    # The subjective estimator compares against any clean recording of somebody else; one fixed clip serves both systems.
    clean = np.frombuffer(corpus.speech(*scenarios.LONG_EN), dtype="<i2").astype(np.float32) / 32768
    estimators = (
        torchaudio.pipelines.SQUIM_SUBJECTIVE.get_model().eval(),
        torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval(),
        torch.from_numpy(clean).unsqueeze(0),
    )
    recognizer = Recognizer(settings().asr_url, speech_key())
    await recognizer.connect()
    report = {}
    try:
        for folder in folders:
            rows = await measure(folder, estimators, recognizer)
            report[Path(folder).name] = {"summary": summarize(rows), "replies": rows}
            print(Path(folder).name, json.dumps(report[Path(folder).name]["summary"], ensure_ascii=False))
    finally:
        await recognizer.close()
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", default="")
    options = parser.parse_args()
    asyncio.run(main(options.folders, options.out))
