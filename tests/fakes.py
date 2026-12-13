"""Deterministic stand-ins for the GPU workers and the chat models, for tests without hardware.

Microphone audio is scripted: a "spoken" frame is PCM whose first bytes name a
word list, so the fake recognizer can tell what has been said so far.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

from server.engine import prompts
from server.engine.brain import BrainError, Delta
from server.engine.session import LiveSession
from server.live_media import LiveMedia
from server.live_sessions import History
from server.live_tools import LiveTools

FRAME = 1024
SILENCE = bytes(FRAME)


def speech(frames):
    """`frames` frames of non-silent PCM."""
    return (b"\x10\x20" * (FRAME // 2)) * frames


def vad(frame):
    return 0.95 if any(frame[:8]) else 0.02


class FakeAsr:
    """Returns the scripted transcript, revealed in proportion to the audio received."""

    def __init__(self, script):
        self.script = list(script)  # one text per utterance, in order
        self.utterances = {}
        self.order = []
        self.dropped = []
        self.corrections = {}  # streamed transcript -> what a fresh pass over the whole utterance hears

    def open(self, key, context=""):
        if key not in self.utterances:
            text = self.script[len(self.order)] if len(self.order) < len(self.script) else ""
            self.utterances[key] = {"text": text, "voiced": 0, "frames": 0}
            self.order.append(key)
        self.current = key

    def feed(self, pcm):
        row = self.utterances[self.current]
        row["frames"] += 1
        row["voiced"] += bool(any(pcm[:8]))

    def _text(self, key, final):
        row = self.utterances[key]
        text = row["text"]
        if isinstance(text, list):  # [(voiced frames needed, text), ...] for utterances that grow in stages
            said = ""
            for needed, part in text:
                if row["voiced"] >= needed:
                    said = part
            return said
        if final:
            return text
        return text[: max(1, len(text) * min(row["voiced"], 40) // 40)] if row["voiced"] else ""

    async def decode(self, key, *, final=False, turn=False, timeout=3.0):
        await asyncio.sleep(0)
        if key not in self.utterances:
            return None
        audio_ms = self.utterances[key]["frames"] * 32
        return {"text": self._text(key, final), "language": "zh", "turn_p": 0.9, "audio_ms": audio_ms}

    async def verify(self, key, timeout=5.0):
        await asyncio.sleep(0)
        text = self._text(key, True)
        return {"text": self.corrections.get(text, text), "changed": text in self.corrections}

    def drop(self, key):
        self.dropped.append(key)

    async def transcribe(self, pcm, timeout=8.0):
        return ""


class FakeSpeech:
    def __init__(self, text, chunk_ms=80, per_char_ms=160):
        self.text = text
        self.chunks = max(1, len(text) * per_char_ms // chunk_ms)
        self.size = 96 * chunk_ms
        self.cancelled = self.failed = False
        self.done = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(0)
        if self.cancelled or self.chunks <= 0:
            self.done = True
            raise StopAsyncIteration
        self.chunks -= 1
        return bytes(self.size)

    def cancel(self):
        self.cancelled = True


class FakeTts:
    def __init__(self):
        self.spoken = []

    def speak(self, text, voice, speed=1.0, style=""):
        self.spoken.append((text, voice))
        return FakeSpeech(text)


class FakeBrain:
    """`labels` maps heard text to a turn or overlap label. `replies` maps user text to a reply or a callable."""

    def __init__(self, labels=None, replies=None, default="好的，我明白了。"):
        self.labels, self.replies, self.default = labels or {}, replies or {}, default
        self.local = SimpleNamespace(name="local", images=True, grammar=True)
        self.cloud = None
        self.deep = None
        self.requests = []
        self.choices = []
        self.notes = []  # transcript handed to the memory note taker
        self.thoughts = []  # questions handed to the reasoning model
        self.delays = {}  # endpoint name -> seconds before its first word

    async def choose(self, messages, labels, *, timeout=0.6, default=None):
        case = json.loads(messages[-1]["content"])
        self.choices.append((tuple(labels), case))
        label = self.labels.get(case["heard"])
        if callable(label):
            label = label(case)
        if label in labels:
            return label
        return "Q" if "Q" in labels else "U"

    async def look(self, images, question, labels=("YES", "NO"), timeout=2.5):
        return "NO"

    async def text(self, endpoint, messages, **options):
        if messages[0]["content"] == prompts.MEMORY_SYSTEM:
            self.notes.append(json.loads(messages[1]["content"]))
            return "用户叫小林，喜欢爬山。"
        if messages[0]["content"] == prompts.REASON_SYSTEM:
            self.thoughts.append((endpoint.name, messages[1]["content"]))
            await asyncio.sleep(self.delays.get(endpoint.name, 0))
            return "最少七场。"
        return "NONE"

    async def complete(self, endpoint, messages, **options):
        return {"content": ""}

    async def stream(self, endpoint, messages, *, tools=None, max_tokens=600, temperature=0.6, **options):
        self.requests.append({"endpoint": endpoint.name, "messages": messages, "tools": tools})
        await asyncio.sleep(self.delays.get(endpoint.name, 0))
        last = messages[-1]
        key = last["content"] if isinstance(last["content"], str) else last["content"][-1]["text"]
        if last["role"] == "tool":
            key = "tool:" + last["content"]
        answer = self.replies.get((endpoint.name, key), self.replies.get(key))
        if answer is None:
            answer = self.replies.get("*", self.default) if last["role"] != "tool" else self.default
        if callable(answer):
            answer = answer(messages)
        if isinstance(answer, BrainError):
            raise answer
        if isinstance(answer, dict):  # a tool call
            yield Delta(tool_calls=[{"id": answer.get("id", "call_1"), "name": answer["name"], "arguments": json.dumps(answer.get("arguments", {}), ensure_ascii=False)}])
            return
        for index in range(0, len(answer), 3):
            await asyncio.sleep(0)
            yield Delta(text=answer[index : index + 3])
        yield Delta(finish="stop")


def settings(front="local"):
    return SimpleNamespace(front=front, search=False, has_cloud=False, has_local=True)


def make_session(script, labels=None, replies=None, history=None, builtins=None, front="local"):
    history = history or History(user="")
    brain = FakeBrain(labels, replies)
    if front != "local":
        brain.cloud = SimpleNamespace(name="cloud", images=True, grammar=False)
    session = LiveSession(
        asr=FakeAsr(script),
        tts=FakeTts(),
        brain=brain,
        vad=vad,
        history=history,
        settings=settings(front),
        toolset=LiveTools(),
        media=LiveMedia(),
        builtins=builtins or {},
    )
    session.configure()
    session.lead = 30.0  # deliver synthesized audio immediately: tests do not wait for real time
    return session


class Driver:
    """Feeds microphone frames and plays the part of a client that acknowledges playback instantly."""

    def __init__(self, session, auto_ack=True):
        self.session, self.auto_ack = session, auto_ack
        self.events = []
        self.audio = []
        self.context = None

    async def pump(self, rounds=6):
        """Let pending tasks run and collect everything the engine emitted."""
        for _ in range(rounds):
            await asyncio.sleep(0.002)
            while not self.session.events.empty():
                item = self.session.events.get_nowait()
                if isinstance(item, bytes):
                    self.audio.append((self.context, item))
                    if self.auto_ack:
                        await self.session.send({"action": "playback.chunk.completed", **self.context})
                    continue
                self.events.append(item)
                action, data = item["action"], item["data"]
                if action == "response.audio.context":
                    self.context = {k: data[k] for k in ("run_id", "turn_id", "chunk_id")}
                elif action == "response.audio.done" and self.auto_ack:
                    await self.session.send({"action": "playback.completed", "run_id": data["run_id"], "turn_id": data["turn_id"]})
                elif action == "response.audio.stop" and self.auto_ack:
                    stopped = {"action": "playback.stopped", "run_id": data["run_id"], "turn_id": data["turn_id"]}
                    await self.session.send({**stopped, "played_audio_ms": 0})

    async def say(self, frames):
        for _ in range(frames):
            await self.session.send(speech(1))
            await self.pump(1)

    async def quiet(self, frames):
        for _ in range(frames):
            await self.session.send(SILENCE)
            await self.pump(1)

    async def settle(self, rounds=60):
        await self.pump(rounds)

    def actions(self):
        return [event["action"] for event in self.events]

    def first(self, action):
        return next((event["data"] for event in self.events if event["action"] == action), None)

    def all(self, action):
        return [event["data"] for event in self.events if event["action"] == action]


@asynccontextmanager
async def engine_factory_context(session):
    try:
        yield session
    finally:
        await session.close()
