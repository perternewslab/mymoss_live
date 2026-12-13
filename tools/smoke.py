"""One command that says whether a deployment works end to end. Run it on the GPU host.

    python -m tools.smoke            # deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"

It talks to the gateway through the real WebSocket protocol, the way a browser
does: microphone frames in real time, playback receipts back. What it says is
synthesized with the service's own voices first, so nothing has to be
downloaded or prepared. Every stage is checked:

  the words are recognized          speech recognition and voice-activity detection
  the turn is taken and answered    turn judgement, a chat model, speech synthesis
  small talk stays local            the on-GPU model answers the greeting
  a question gets a right answer    the hosted model, when one is configured
  speaking over the answer stops it full duplex

One line per check, and exit status 0 only when all of them pass. Latency is
printed, and only fails the run when it is far outside the normal range.
"""

import asyncio
import json
import sys
import time

import numpy as np
import soxr

from server.config import settings, speech_key
from server.speech.client import Synthesizer
from tools.duplex.client import LiveClient
from tools.duplex.report import distance, squash
from tools.duplex.run import MODEL, target

SPEAKER = "laochen"  # the "user": a voice other than the assistant's
GREETING = "你好，今天过得怎么样？"
QUESTION = "请问一年有几个季节？"
LONG = "请你详细介绍一下太阳系的八大行星，每一颗都讲一讲它的特点。"
STOP = "等一下，先停一下。"
SLOW_MS = 4000


async def voice(tts, text):
    """16 kHz microphone audio of `text`, spoken by one of the service's own voices."""
    pcm = b""
    async for chunk in tts.speak(text, SPEAKER):
        pcm += chunk
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if len(samples) < 4800:
        raise RuntimeError("the synthesis worker returned no audio")
    return (np.clip(soxr.resample(samples, 48000, 16000), -1, 1) * 32767).astype("<i2").tobytes()


def close_enough(said, heard):
    said, heard = squash(said), squash(heard)
    return bool(heard) and distance(said, heard) <= max(1, len(said) // 5)


async def ask(c, pcm, name):
    """Say one thing and wait for the spoken answer. Returns what was observed."""
    utt = await c.say(pcm, name)
    hit = await c.wait_reply_started(utt.end, 20)
    seen = {"heard": "", "label": None, "first_audio_ms": None, "reply": ""}
    decision = c.trace.find("input.completed", after=utt.start)
    if decision:
        seen["label"] = (decision[1].get("decision") or {}).get("label")
    if hit:
        run, at = hit
        seen["first_audio_ms"] = round((at - utt.end) * 1000)
        await c.wait_reply_finished(run, 60)
        await c.wait_quiet(0.8, 30)
        seen["reply"] = c.trace.transcript(run)
    texts = c.trace.user_texts()
    seen["heard"] = texts[-1] if texts else ""
    return seen


async def interrupt(c, opener, overlay):
    """Start a long answer and speak over it. Returns how long the answer kept sounding, or None if it never stopped."""
    utt = await c.say(opener, "long")
    hit = await c.wait_reply_started(utt.end, 20)
    if not hit:
        return None
    run, at = hit
    await c.until(lambda: time.perf_counter() >= at + 1.5, 10)
    over = await c.say(overlay, "stop")
    stopped = await c.until(lambda: c.trace.stops.get(run), 4)
    await c.wait_quiet(1.0, 20)
    return round((stopped - over.start) * 1000) if stopped else None


async def main():
    config = settings()
    hybrid = config.front == "hybrid" and config.has_cloud and config.has_local
    results = []

    def check(name, passed, detail=""):
        results.append(passed)
        print(f"  {'pass' if passed else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)

    tts = Synthesizer(config.tts_url, speech_key())
    try:
        await tts.connect()
        clips = [await voice(tts, text) for text in (GREETING, QUESTION, LONG, STOP)]
        check("speech synthesis answers", True, f"{sum(len(c) for c in clips) / 32000:.1f} s of test speech")
    except Exception as exc:
        check("speech synthesis answers", False, f"{type(exc).__name__}: {exc}"[:120])
        return 1
    finally:
        await tts.close()

    base, headers = target("local")
    try:
        async with LiveClient(f"{base}?model={MODEL}", headers=headers, name="smoke") as c:
            await c.attach()
            await c.update(persona={"name": "小芽", "prompt": "你是小芽，一位友好的语音助手。"}, instructions="用自然、简洁的口语回答，一两句话。")
            await c.media(playback="client")
            await c.microphone(True)
            await c.sleep(0.5)
            check("the gateway accepts a session", True, f"model routing: {config.front}")

            first = await ask(c, clips[0], "greeting")
            check("the greeting is recognized", close_enough(GREETING, first["heard"]), first["heard"])
            check("the greeting is answered aloud", bool(first["reply"]), f"{first['first_audio_ms']} ms to first sound: {first['reply'][:30]}")
            if hybrid:
                check("small talk is answered by the local model", first["label"] == "Q", f"judged {first['label']}")

            second = await ask(c, clips[1], "question")
            check("the question is recognized", close_enough(QUESTION, second["heard"]), second["heard"])
            check("the question is answered correctly", "四" in second["reply"] or "4" in second["reply"], f"{second['first_audio_ms']} ms to first sound: {second['reply'][:30]}")
            if hybrid:
                check("questions go to the hosted model", second["label"] == "T", f"judged {second['label']}")

            stop_ms = await interrupt(c, clips[2], clips[3])
            check("speaking over the answer stops it", stop_ms is not None and stop_ms < 2500, f"silent {stop_ms} ms after the user began")

            slow = [ms for ms in (first["first_audio_ms"], second["first_audio_ms"]) if ms is None or ms > SLOW_MS]
            check("answers start within a few seconds", not slow, f"{first['first_audio_ms']} ms and {second['first_audio_ms']} ms")
            await c.close()
            check("the session closes cleanly", c.error is None, json.dumps(c.trace.usage, ensure_ascii=False)[:120])
    except Exception as exc:
        check("the conversation ran to the end", False, f"{type(exc).__name__}: {exc}"[:160])
    passed = all(results)
    print(("ALL CHECKS PASSED" if passed else "SOME CHECKS FAILED: see deploy/README.md, section on failures"), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        raise SystemExit(0)
    raise SystemExit(asyncio.run(main()))
