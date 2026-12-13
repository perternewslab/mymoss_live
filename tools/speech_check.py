"""Self-test for the two speech workers. Run on the host where they listen.

    python -m tools.speech_check

Synthesizes fixed sentences with every built-in voice, streams the audio back
into the recognizer the way a live call would (growing buffer, periodic partial
decodes, final decode) and reports first-audio latency, real-time factor,
recognition latency and round-trip accuracy. Also checks three simultaneous
synthesis streams and cancellation.
"""

import asyncio
import json
import time
import unicodedata

import numpy as np
import soxr
from websockets.asyncio.client import connect

from server.config import settings, speech_key

SENTENCES = {
    "zh": ["你好呀，今天过得怎么样？", "一年有四个季节，分别是春天、夏天、秋天和冬天。", "明天下午三点二十，记得去三号楼开会。"],
    "en": ["Hi there, how is your day going?", "The capital of France is Paris, and it is famous for the Eiffel Tower."],
}  # fmt: skip


def squash(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


class Speaker:
    def __init__(self, ws):
        self.ws, self.next = ws, 0
        self.waiting = {}

    async def pump(self):
        async for message in self.ws:
            if isinstance(message, bytes):
                number = int.from_bytes(message[:4], "little")
                if number in self.waiting:
                    self.waiting[number].put_nowait(message[4:])
            else:
                data = json.loads(message)
                if data.get("op") in ("done", "error") and data.get("n") in self.waiting:
                    self.waiting[data["n"]].put_nowait(data)
                elif data.get("op") == "voices":
                    self.voices.set_result(data["voices"])

    async def list_voices(self):
        self.voices = asyncio.get_running_loop().create_future()
        await self.ws.send(json.dumps({"op": "voices"}))
        return await self.voices

    async def say(self, text, voice, cancel_after=None):
        self.next += 1
        number = self.next
        inbox = self.waiting[number] = asyncio.Queue()
        started = time.perf_counter()
        await self.ws.send(json.dumps({"op": "synth", "n": number, "text": text, "voice": voice}))
        first, audio = None, bytearray()
        while True:
            try:
                item = await asyncio.wait_for(inbox.get(), 2.0 if cancel_after else 30)
            except TimeoutError:
                break
            if isinstance(item, dict):
                break
            first = first or time.perf_counter() - started
            audio.extend(item)
            if cancel_after and len(audio) / 96000 >= cancel_after:
                await self.ws.send(json.dumps({"op": "cancel", "n": number}))
                cancel_after = 1e9
        del self.waiting[number]
        seconds = len(audio) / 96000
        return dict(first_ms=round((first or 0) * 1000), seconds=round(seconds, 2), wall=time.perf_counter() - started, pcm=bytes(audio))


async def recognize(ws, pcm48, name):
    """Feed audio in real-time-sized pieces, asking for a partial every 300 ms."""
    samples = np.frombuffer(pcm48, dtype="<i2").astype(np.float32)
    pcm16 = soxr.resample(samples, 48000, 16000).astype("<i2").tobytes()
    await ws.send(json.dumps({"op": "open", "utt": name}))
    partial_ms, sequence = [], 0
    for offset in range(0, len(pcm16), 9600):
        await ws.send(pcm16[offset : offset + 9600])
        sequence += 1
        started = time.perf_counter()
        await ws.send(json.dumps({"op": "decode", "utt": name, "seq": sequence}))
        while True:
            reply = json.loads(await ws.recv())
            if reply.get("op") == "result" and reply.get("seq") == sequence:
                partial_ms.append((time.perf_counter() - started) * 1000)
                break
    started = time.perf_counter()
    await ws.send(json.dumps({"op": "decode", "utt": name, "seq": sequence + 1, "final": True, "turn": True}))
    while True:
        reply = json.loads(await ws.recv())
        if reply.get("op") == "result" and reply.get("final"):
            break
    final_ms = (time.perf_counter() - started) * 1000
    await ws.send(json.dumps({"op": "close", "utt": name}))
    return reply, float(np.median(partial_ms)), final_ms


async def main():
    config = settings()
    headers = {"Authorization": "Bearer " + speech_key()}
    async with connect(config.tts_url, additional_headers=headers, max_size=8 << 20) as tts_ws, connect(
        config.asr_url, additional_headers=headers, max_size=8 << 20
    ) as asr_ws:
        speaker = Speaker(tts_ws)
        pump = asyncio.create_task(speaker.pump())
        voices = await speaker.list_voices()
        print("voices:", ", ".join(f"{v['id']}({v['language']})" for v in voices))
        errors = total = 0
        firsts, factors, finals = [], [], []
        for voice in voices:
            for index, text in enumerate(SENTENCES.get(voice["language"], SENTENCES["en"])):
                spoken = await speaker.say(text, voice["id"])
                heard, partial_ms, final_ms = await recognize(asr_ws, spoken["pcm"], f"{voice['id']}-{index}")
                wrong = distance(squash(text), squash(heard["text"]))
                errors += wrong
                total += len(squash(text))
                rms = float(np.sqrt((np.frombuffer(spoken["pcm"], dtype="<i2").astype(np.float64) ** 2).mean())) / 32768
                firsts.append(spoken["first_ms"])
                factors.append(spoken["wall"] / max(spoken["seconds"], 0.01))
                finals.append(final_ms)
                print(
                    f"{voice['id']:9s} first={spoken['first_ms']:4d}ms rtf={factors[-1]:.2f} audio={spoken['seconds']:5.2f}s "
                    f"rms={rms:.3f} | asr partial={partial_ms:3.0f}ms final={final_ms:3.0f}ms turn_p={heard.get('turn_p')} "
                    f"err={wrong} | {heard['text']}"
                )
        print(
            f"\nfirst audio median {np.median(firsts):.0f} ms (after the first use of each voice), "
            f"rtf median {np.median(factors):.2f}, final decode median {np.median(finals):.0f} ms, "
            f"round-trip errors {errors}/{total} = {100 * errors / max(total, 1):.2f}%"
        )
        # Three conversations speaking at once.
        started = time.perf_counter()
        long = "今天我们来聊一聊太阳系。太阳系一共有八大行星，离太阳最近的是水星，然后是金星、地球和火星。"
        results = await asyncio.gather(*(speaker.say(long, v["id"]) for v in voices[:3]))
        wall = time.perf_counter() - started
        # Each stream must be produced faster than it plays, or its listener hears gaps.
        pace = [r["wall"] / max(r["seconds"], 0.01) for r in results]
        print(
            "3 parallel streams: first audio",
            [r["first_ms"] for r in results],
            "ms, audio",
            [r["seconds"] for r in results],
            f"s generated in {wall:.2f}s, time per second of audio",
            [round(x, 2) for x in pace],
            "-> keeps up with three people listening at once" if max(pace) < 1 else "-> TOO SLOW for three at once",
        )
        cancelled = await speaker.say(long, voices[0]["id"], cancel_after=1.0)
        print(f"cancel after 1.0 s: received {cancelled['seconds']} s of audio (full sentence is about {results[0]['seconds']} s)")
        pump.cancel()
    # One listener is what every deployment must manage; three at once is a statement about capacity.
    healthy = total and errors / total <= 0.02 and np.median(factors) < 0.8 and np.median(firsts) < 500
    print("speech check passed" if healthy else "SPEECH CHECK FAILED: accuracy, speed or first-audio delay is out of range")
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
