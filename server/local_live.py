"""On-device provider for the family's voice-only live session protocol."""

import asyncio
import re
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from . import live_terms

FRAME = 1024  # 32 ms, mono PCM16 at 16 kHz
CHUNK = 7680  # 80 ms, mono PCM16 at 48 kHz


class LocalError(Exception):
    def __init__(self):
        super().__init__("家庭电脑上的语音服务暂时不可用，请稍后重试或请家长陪练。")


def configured():
    try:
        from . import local_audio, local_brain

        return local_audio.configured() and local_brain.configured()
    except (ImportError, OSError):
        return False


async def assess(prompt, fields):
    try:
        from . import local_brain

        async with asyncio.timeout(30):
            return await local_brain.assess(prompt, fields)
    except Exception:
        raise LocalError() from None


@dataclass
class _Turn:
    key: str
    pcm: bytearray
    row: dict = field(default_factory=lambda: {"text": "", "reply": ""})
    quiet: int = 0
    partial: asyncio.Task | None = None
    draft: asyncio.Task | None = None
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    recognized: asyncio.Event = field(default_factory=asyncio.Event)
    output: str = ""
    chunks: deque = field(default_factory=deque)
    sent: int = 0
    finished: bool = False
    failed: bool = False
    waiting_tool: bool = False

    @property
    def ids(self):
        return {"run_id": "reply-" + self.key, "turn_id": self.key}


async def _phrases(stream):
    """Send a short first clause to the voice while the rest is still decoding."""
    sentence = ""
    for_first = True
    async for delta in stream:
        for ch in delta:
            if ch in "*_#\u0060":
                continue
            sentence += ch
            length = len(sentence.strip())
            if not length:
                continue
            if (
                ch in "。！？!?\n"
                or (ch == "." and length >= 5 and not sentence[-2].isdigit())
                or (ch in "，,；;：" and length >= (4 if for_first else 10))
                or (length >= (14 if for_first else 28) and ("\u4e00" <= ch <= "\u9fff" or ch == " "))
                or length >= 90
            ):
                if any(c.isalnum() for c in sentence):
                    yield sentence
                    for_first = False
                sentence = ""
    if any(c.isalnum() for c in sentence):
        yield sentence


class LocalConnection:
    """One isolated mic, VAD state, conversation and playback clock per WebSocket."""

    def __init__(self, prompt, audio, brain, vad):
        self.prompt, self.audio, self.brain, self.vad = prompt, audio, brain, vad
        self.question, self.vocab = live_terms.lesson(prompt)
        self.turns = []
        self.usage = {"provider": "local", "audio_duration_ms": 0}
        self.events = asyncio.Queue(maxsize=256)
        self.tasks = set()
        self.tail = bytearray()
        self.pre = deque(maxlen=7)
        self.samples = self.onset = self.number = 0
        self.listening = self.speaking = None
        self.vad_threshold = 0.52
        self.endpoint = 20
        self.semantic_interrupt = True
        self.overlap = []
        self.lead = 0.18

    def _task(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def _emit(self, action, **data):
        self.events.put_nowait({"action": action, "data": data})

    async def recv(self):
        event = await self.events.get()
        if event is None:
            raise LocalError()
        return event

    def _receipt(self, data):
        turn = self.speaking
        if not turn or any(data.get(k) != v for k, v in turn.ids.items()):
            return
        if data["action"] == "playback.chunk.completed" and turn.chunks:
            key, end = turn.chunks[0]
            if key == data.get("chunk_id"):
                turn.chunks.popleft()
                turn.row["reply"] = turn.output[:end].strip()
        elif data["action"] == "playback.completed" and turn.finished and not turn.chunks:
            turn.row["reply"] = turn.output.strip()
            self._emit("response.ended", **turn.ids, status="completed")
            self.speaking = None

    def _interrupt(self):
        if turn := self.speaking:
            self.speaking = None
            turn.draft.cancel()
            if turn.sent:
                self._emit("response.audio.stop", **turn.ids, reason="interrupted")
            # Only acknowledged audio belongs in the next prompt and the assessment.
            self._emit("response.interrupted", **turn.ids, text=turn.row["reply"], reason="speech")

    async def send(self, frame):
        if not isinstance(frame, bytes):
            self._receipt(frame)
            return
        self.samples += len(frame) // 2
        self.usage["audio_duration_ms"] = self.samples // 16
        self.tail.extend(frame)
        while len(self.tail) >= FRAME:
            block = bytes(self.tail[:FRAME])
            del self.tail[:FRAME]
            # One small streaming VAD invocation. All model inference runs off-loop.
            try:
                prob = await asyncio.to_thread(self.vad, block)
            except Exception:
                raise LocalError() from None
            await self._frame(block, prob)

    async def _frame(self, block, prob):
        # During playback, delay destructive interruption briefly to distinguish
        # actual speech from a click or a brief listener acknowledgement.
        if self.semantic_interrupt and (
            self.overlap or (self.speaking and self.speaking.sent and not self.listening)
        ):
            if not self.overlap and prob < self.vad_threshold:
                self.pre.append(block)
                return
            self.overlap.append((block, prob))
            count = len(self.overlap)
            if count < 3:
                return
            silent = all(p < 0.35 for _, p in self.overlap[-3:])
            # When the first quiet frame lands at the decision boundary,
            # finish the three-frame silence check before canceling playback.
            # Continuous speech still takes the normal path after 20 frames.
            if not silent and (count < 20 or (count < 22 and prob < 0.35)):
                return
            captured, self.overlap = self.overlap, []
            if silent:
                if count < 7:
                    return
                pcm = b"".join(self.pre) + b"".join(x for x, _ in captured)
                try:
                    short = await asyncio.to_thread(self.audio.transcribe, pcm)
                except Exception:
                    short = ""
                clean = re.sub(r"\W", "", short).casefold()
                # Keep stop / correction commands even when very short.
                if not clean or re.fullmatch(r"(嗯|哦|噢|对|是|好的?|啊|呀|哎|ok|uh|mm|yeah|right)+", clean):
                    return
                # A brief doubled syllable can be transcribed as a repeated
                # word. Keep explicit stop / correction phrases and numbers.
                if re.fullmatch(r"(\w{1,2})\1", clean) and not re.search(
                    r"[停不等错慢别改零一二三四五六七八九十\d]|stop|no|wait", clean
                ):
                    return
            for buffered, confidence in captured:
                await self._listen(buffered, confidence)
            return
        await self._listen(block, prob)

    async def _listen(self, block, prob):
        turn = self.listening
        if not turn:
            self.pre.append(block)
            self.onset = self.onset + 1 if prob >= self.vad_threshold else 0
            if self.onset < 2:
                return
            self.onset = 0
            self.number += 1
            self._interrupt()
            self.listening = _Turn(str(self.number), bytearray(b"".join(self.pre)))
            self.pre.clear()
            self._emit("input.speech.started", turn=self.listening.key)
            return
        turn.pcm.extend(block)
        if prob >= 0.35:
            turn.quiet = 0
            if turn.draft:
                turn.draft.cancel()
                turn.draft = None
                turn.recognized.clear()
                turn.row["text"] = ""
                turn.failed = False
            if len(turn.pcm) % (48 * FRAME) == 0 and (not turn.partial or turn.partial.done()):
                turn.partial = self._task(self._partial(turn, bytes(turn.pcm)))
        else:
            turn.quiet += 1
        if turn.quiet == 8:
            self._prepare(turn)
        # A short pause can be a child thinking mid-sentence. Run inference during
        # the pause but withhold all replies until it becomes a genuine endpoint.
        incomplete = re.search(
            r"(因为|如果|所以|但是|然后|等于|还有|比如|就是|呃|例如|首先|接着|乘以|除以|and|because|equals|[，、：])[。.!？? ]*$",
            turn.row["text"],
            re.I,
        )
        if turn.quiet >= (48 if incomplete else self.endpoint) or len(turn.pcm) >= 30 * 32000:
            await self._commit(turn)

    async def _partial(self, turn, pcm):
        try:
            text = await asyncio.to_thread(self.audio.transcribe, pcm)
            if text and turn is self.listening and not turn.draft:
                self._emit("input.transcript.updated", turn=turn.key, text=text)
        except Exception:
            # Interim captions are optional. Final recognition reports any failure.
            pass

    def _prepare(self, turn):
        if turn.partial:
            turn.partial.cancel()
        if not turn.draft:
            turn.draft = self._task(self._respond(turn, bytes(turn.pcm)))

    async def _commit(self, turn, *, ending=False):
        self._prepare(turn)
        await turn.recognized.wait()
        if turn.failed:
            raise LocalError()
        self.listening = None
        self._emit("input.speech.stopped", turn=turn.key)
        text = turn.row["text"]
        self._emit("input.transcript.done", turn=turn.key, text=text)
        if text:
            self.turns.append(turn.row)
        if ending or not text:
            turn.draft.cancel()
            return
        self.speaking = turn
        self._emit("input.completed", turn=turn.key, run_id=turn.ids["run_id"], outcome="response")
        self._emit("response.created", **turn.ids, kind="speech")
        turn.committed.set()

    async def _respond(self, turn, pcm):
        try:
            async with asyncio.timeout(6):
                text = (await asyncio.to_thread(self.audio.transcribe, pcm)).strip()
                if text and self.vocab:
                    readings = await asyncio.to_thread(live_terms.readings)
                    choices = live_terms.variants(text, self.vocab, readings)
                    if len(choices) > 1:
                        text = choices[await self.brain.choose_spelling(self.question, choices)]
            turn.row["text"] = text
            turn.recognized.set()
            if not text:
                return
            history = [*self.turns[-8:], turn.row.copy()]
            prepared = asyncio.Queue(maxsize=2)
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._synthesize(history, prepared))
                await turn.committed.wait()
                await self._play(turn, prepared)
        except Exception:
            turn.failed = True
            turn.recognized.set()
            if turn.committed.is_set():
                await self.events.put(None)

    async def _synthesize(self, history, prepared):
        async with asyncio.timeout(35):
            stream = self.brain.reply(self.prompt, history)
            async for phrase in _phrases(stream):
                pcm = await asyncio.to_thread(self.audio.synthesize, phrase.strip())
                if not pcm or len(pcm) % 2:
                    raise LocalError()
                await prepared.put((phrase, pcm))
            await prepared.put(None)

    async def _play(self, turn, prepared):
        # Keep only a small amount of PCM ahead of the real playhead so a stop
        # never sits behind seconds of audio in the WebSocket transport.
        clock = asyncio.get_running_loop().time
        playhead = 0
        while part := await prepared.get():
            phrase, pcm = part
            offset = len(turn.output)
            turn.output += phrase
            if not turn.sent:
                self._emit("response.audio.started", **turn.ids, kind="speech")
            self._emit("output.transcript.updated", **turn.ids, text=turn.output.strip())
            for i in range(0, len(pcm), CHUNK):
                chunk = pcm[i : i + CHUNK]
                await asyncio.sleep(max(0, playhead - clock() - self.lead))
                playhead = max(playhead, clock()) + len(chunk) / 96000
                turn.sent += 1
                key = str(turn.sent)
                end = offset + len(phrase) * (i + len(chunk)) // len(pcm)
                turn.chunks.append((key, end))
                self._emit("response.audio.context", **turn.ids, chunk_id=key, duration_ms=len(chunk) / 96)
                self.events.put_nowait(chunk)
        if turn.waiting_tool and not turn.sent:
            self._emit("response.ended", **turn.ids, status="completed")
            if self.speaking is turn:
                self.speaking = None
            return
        if not turn.sent:
            raise LocalError()
        turn.finished = True
        self._emit("output.transcript.done", **turn.ids, text=turn.output.strip())
        self._emit("response.audio.done", **turn.ids)

    async def finish(self):
        for block, prob in self.overlap:
            await self._listen(block, prob)
        self.overlap.clear()
        self._interrupt()
        if turn := self.listening:
            turn.pcm.extend(self.tail)
            await self._commit(turn, ending=True)

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


@asynccontextmanager
async def open_live(prompt, *, connection_cls=LocalConnection):
    try:
        from . import local_audio, local_brain

        async with asyncio.timeout(24):
            await asyncio.gather(asyncio.to_thread(local_audio.warmup), local_brain.warmup())
            vad = await asyncio.to_thread(local_audio.create_vad)
    except Exception:
        raise LocalError() from None
    conn = connection_cls(prompt, local_audio, local_brain, vad)
    try:
        yield conn
    finally:
        await conn.close()
