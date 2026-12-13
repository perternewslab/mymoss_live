"""Async clients for the two speech workers. One pair per conversation.

Everything is ordered through a single writer per connection, so microphone
audio and decode requests reach the recognizer in the order they were issued.
"""

import asyncio
import json
from contextlib import suppress

from websockets.asyncio.client import connect


class SpeechError(RuntimeError):
    def __init__(self, what="speech worker unavailable"):
        super().__init__(what)


class _Link:
    def __init__(self, url, key):
        self.url, self.key = url, key
        self.ws = None
        self.outbox = asyncio.Queue()
        self.tasks = []
        self.closed = False

    async def connect(self):
        try:
            self.ws = await connect(
                self.url,
                additional_headers={"Authorization": "Bearer " + self.key},
                max_size=8 << 20,
                compression=None,
                ping_interval=None,
                open_timeout=8,
                proxy=None,
            )
        except Exception:
            raise SpeechError() from None
        self.tasks = [asyncio.create_task(self._write()), asyncio.create_task(self._read())]

    async def _write(self):
        try:
            while True:
                item = await self.outbox.get()
                await self.ws.send(item)
        except asyncio.CancelledError:
            raise
        except Exception:
            self._lost()

    async def _read(self):
        try:
            async for message in self.ws:
                self.receive(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        self._lost()

    def _lost(self):
        if not self.closed:
            self.closed = True
            self.on_lost()

    def on_lost(self):
        pass

    def receive(self, message):
        raise NotImplementedError

    def send(self, item):
        if not self.closed:
            self.outbox.put_nowait(item if isinstance(item, (bytes, bytearray)) else json.dumps(item, ensure_ascii=False))

    async def close(self):
        self.closed = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.ws is not None:
            with suppress(Exception):
                await self.ws.close()


class Recognizer(_Link):
    """Streaming recognition of the utterance in progress."""

    def __init__(self, url, key):
        super().__init__(url, key)
        self.waiting = {}
        self.sequence = 0

    def on_lost(self):
        for future in self.waiting.values():
            if not future.done():
                future.set_result(None)
        self.waiting.clear()

    def receive(self, message):
        if isinstance(message, bytes):
            return
        reply = json.loads(message)
        op = reply.get("op")
        key = (
            ("result", reply.get("utt"), reply.get("seq"))
            if op == "result"
            else ("verified", reply.get("utt"))
            if op == "verified"
            else ("transcribed", reply.get("id"))
        )
        future = self.waiting.pop(key, None)
        if future is not None and not future.done():
            future.set_result(reply)

    def open(self, utterance, context=""):
        self.send({"op": "open", "utt": utterance, "context": context})

    def feed(self, pcm):
        self.send(pcm)

    async def _ask(self, key, request, timeout):
        if self.closed:
            return None
        future = self.waiting[key] = asyncio.get_running_loop().create_future()
        self.send(request)
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            self.waiting.pop(key, None)
            return None

    async def decode(self, utterance, *, final=False, turn=False, timeout=3.0):
        """Hypothesis for the audio fed so far: {text, language, turn_p?, audio_ms} or None."""
        self.sequence += 1
        request = {"op": "decode", "utt": utterance, "seq": self.sequence, "final": final, "turn": turn}
        return await self._ask(("result", utterance, self.sequence), request, timeout)

    async def verify(self, utterance, timeout=5.0):
        return await self._ask(("verified", utterance), {"op": "verify", "utt": utterance}, timeout)

    def drop(self, utterance):
        self.send({"op": "close", "utt": utterance})

    async def transcribe(self, pcm, timeout=8.0):
        """One complete clip of 16 kHz PCM16 (not the live microphone)."""
        self.sequence += 1
        name = f"clip{self.sequence}"
        if self.closed:
            return ""
        future = self.waiting[("transcribed", name)] = asyncio.get_running_loop().create_future()
        self.send({"op": "transcribe", "id": name})
        self.send(bytes(pcm))
        try:
            reply = await asyncio.wait_for(future, timeout)
        except TimeoutError:
            self.waiting.pop(("transcribed", name), None)
            return ""
        return (reply or {}).get("text", "")


class Speech:
    """One phrase being synthesized. Iterate for 48 kHz PCM16 chunks; cancel() stops generation."""

    def __init__(self, link, number, text):
        self.link, self.number, self.text = link, number, text
        self.inbox = asyncio.Queue()
        self.done = False
        self.failed = False
        self.audio_ms = 0.0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.done and self.inbox.empty():
            raise StopAsyncIteration
        item = await self.inbox.get()
        if item is None:
            raise StopAsyncIteration
        self.audio_ms += len(item) / 96
        return item

    def cancel(self):
        if not self.done:
            self.done = True
            self.link.send({"op": "cancel", "n": self.number})
            self.link.streams.pop(self.number, None)
            self.inbox.put_nowait(None)


class Synthesizer(_Link):
    def __init__(self, url, key):
        super().__init__(url, key)
        self.streams = {}
        self.number = 0
        self.replies = {}

    def on_lost(self):
        for stream in list(self.streams.values()):
            stream.failed = stream.done = True
            stream.inbox.put_nowait(None)
        self.streams.clear()
        for future in self.replies.values():
            if not future.done():
                future.set_result(None)

    def receive(self, message):
        if isinstance(message, bytes):
            stream = self.streams.get(int.from_bytes(message[:4], "little"))
            if stream is not None:
                stream.inbox.put_nowait(message[4:])
            return
        reply = json.loads(message)
        op = reply.get("op")
        if op in ("done", "error") and "n" in reply:
            stream = self.streams.pop(reply["n"], None)
            if stream is not None:
                stream.done = True
                stream.failed = op == "error"
                stream.inbox.put_nowait(None)
        elif op in ("voices", "registered") or (op == "error" and "register" in reply):
            future = self.replies.pop("voices" if op == "voices" else "register", None)
            if future is not None and not future.done():
                future.set_result(reply)

    def speak(self, text, voice, speed=1.0, style=""):
        if self.closed:
            raise SpeechError()
        self.number += 1
        stream = self.streams[self.number] = Speech(self, self.number, text)
        self.send({"op": "synth", "n": self.number, "text": text, "voice": voice, "speed": speed, "style": style})
        return stream

    async def _ask(self, key, request, payload=None, timeout=30.0):
        if self.closed:
            raise SpeechError()
        future = self.replies[key] = asyncio.get_running_loop().create_future()
        self.send(request)
        if payload is not None:
            self.send(payload)
        try:
            reply = await asyncio.wait_for(future, timeout)
        except TimeoutError:
            raise SpeechError("speech worker timed out") from None
        if reply is None:
            raise SpeechError()
        return reply

    async def voices(self):
        return (await self._ask("voices", {"op": "voices"}, timeout=10))["voices"]

    async def register(self, voice_id, name, language, pcm, rate):
        request = {"op": "register", "id": voice_id, "name": name, "language": language, "rate": rate}
        reply = await self._ask("register", request, bytes(pcm), timeout=60)
        if reply.get("op") != "registered":
            raise ValueError(reply.get("message", "voice registration failed"))
        return reply["voice"]
