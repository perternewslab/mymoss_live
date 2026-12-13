"""One assistant reply: generation, synthesis, paced delivery and playback accounting.

A reply may be prepared before the user's turn is confirmed. Nothing reaches the
client until ``release()``; a reply that is never released leaves no trace.
"""

import asyncio
import json
import secrets
import time
from collections import deque
from contextlib import suppress

from . import context
from .brain import BrainError
from .text import Phraser, clean_for_speech, declines, detect_language, spoken_length

CHUNK_MS = 80
MAX_BUFFER_MS = 6000  # synthesized audio waiting to be delivered
TOOL_ROUNDS = 5
BRIDGE_AFTER_S = 2.0  # the user has been waiting this long and the hosted model has not said anything yet
BRIDGE_HEAD_START_S = 1.6  # ...and it has had at least this long to answer
# Said first when an answer is very late (a stalled network, a tool call the model did not announce), so that the
# silence does not sound like a dropped call. It delays the answer by its own length, hence the high threshold.
# Only phrases that every built-in voice pronounces reliably as a two-syllable utterance are listed.
BRIDGES = {"zh": "我想想啊，", "en": "Let's see,"}


def join(left, right):
    """Concatenate phrases, adding a space only between Latin-script words."""
    if left and right and left[-1].isascii() and right[0].isascii() and not left[-1].isspace():
        return left + " " + right
    return left + right


class Phrase:
    __slots__ = ("text", "start", "expected_ms", "ready_ms", "sent_ms", "done")

    def __init__(self, text, start, rate):
        self.text, self.start = text, start
        self.expected_ms = max(300.0, spoken_length(text) * rate)  # refined as audio arrives
        self.ready_ms = 0.0  # synthesized so far
        self.sent_ms = 0.0
        self.done = False

    def position(self):
        """Characters of this phrase covered by the audio delivered so far."""
        total = self.ready_ms if self.done else max(self.expected_ms, self.ready_ms * 1.05)
        return min(len(self.text), round(len(self.text) * self.sent_ms / max(total, 1.0)))


class Reply:
    def __init__(
        self,
        session,
        turn,
        *,
        kind="speech",
        user_text=None,
        route="Q",
        speech=None,
        task=None,
        extra=None,
        client_event_id=None,
        images=(),
        vision_source="",
        remember=True,
        language="",
        producer=None,
        fields=None,
        waited=False,
    ):
        self.session = session
        self.turn = turn
        self.run_id = "run_" + secrets.token_hex(12)
        self.kind, self.route = kind, route
        self.user_text, self.speech, self.task = user_text, speech, task
        self.extra = list(extra or ())
        self.client_event_id = client_event_id
        self.images, self.vision_source = list(images), vision_source
        self.remember = remember
        self.producer = producer  # async iterator of text, instead of a chat turn
        self.fields = dict(fields or {})  # extra data on audio and caption events
        self.sent = asyncio.Event()  # all audio delivered, or the reply ended
        self.language_hint = language
        self.speed = None  # overrides the session's speaking rate
        self.voice = session.voice
        self.text = ""  # everything queued for speech so far
        self.phrases = []
        self.audio = asyncio.Queue()  # (phrase, pcm) pairs, None at the end
        self.buffered_ms = 0.0
        self.space = asyncio.Event()
        self.space.set()
        self.speaking = asyncio.Lock()  # one phrase is synthesized at a time, so their audio cannot interleave
        self.waited = waited or user_text is not None  # somebody is waiting for this answer
        self.bridged = False
        self.released = asyncio.Event()
        self.created = False  # response.created was sent
        self.audible = False  # audio was delivered
        self.sent_all = False
        self.stopped = False
        self.terminal = False
        self.status = None
        self.ended = asyncio.Event()
        self.pending = deque()  # delivered chunks awaiting a playback receipt
        self.heard_chars = 0
        self.heard_ms = 0.0
        self.sent_ms = 0.0
        self.sent_chars = 0
        self.play_end = 0.0  # client playhead estimate (monotonic seconds)
        self.first_sent = None
        self.stop_receipt = asyncio.Event()
        self.finished = asyncio.Event()  # playback.completed arrived
        self.streams = set()
        self.tasks = []
        self.calls = {}  # call_id -> future for synchronous client tools
        self.outbox = []  # events held back until release
        self.item_id = None
        self.used_cloud = False
        self.calls_made = False
        self.skip_item = None  # callable returning the history id of the user turn being answered
        self.timeline = {"created": time.monotonic()}

    # ---- identity ----------------------------------------------------
    @property
    def ids(self):
        return {"run_id": self.run_id, "turn_id": self.turn}

    def emit(self, action, **data):
        """Events of an unreleased reply wait until the turn is confirmed."""
        if self.released.is_set():
            self.session.emit(action, **data)
        else:
            self.outbox.append((action, data))

    # ---- lifecycle ---------------------------------------------------
    def start(self):
        self.tasks = [asyncio.create_task(self._run()), asyncio.create_task(self._play())]
        if self.waited and self.speech is None and self.producer is None:
            self.tasks.append(asyncio.create_task(self._bridge()))
        return self

    async def _bridge(self):
        """If the hosted model is late, say that the answer is coming instead of leaving silence."""
        await self.released.wait()
        waiting_since = self.timeline.get("speech_end") or self.timeline["created"]
        due = max(waiting_since + BRIDGE_AFTER_S, self.timeline["created"] + BRIDGE_HEAD_START_S)
        await asyncio.sleep(max(0.0, due - time.monotonic()))
        if self.phrases or self.stopped or self.terminal or self.route != "T" or not self.used_cloud:
            return
        text = BRIDGES.get(self._spoken_language())
        if text:
            self.bridged = True
            self.timeline["bridge"] = time.monotonic()
            with suppress(BrainError):
                await self._say(text)

    def release(self):
        """The turn is confirmed: announce the reply and let audio flow."""
        if self.released.is_set():
            return
        info = {"client_event_id": self.client_event_id} if self.client_event_id else {}
        self.session.runs[self.run_id] = self
        self.session.emit("response.created", **self.ids, kind=self.kind, **info)
        self.created = True
        self.timeline["released"] = time.monotonic()
        self.released.set()
        for action, data in self.outbox:
            self.session.emit(action, **data)
        self.outbox.clear()

    async def _run(self):
        try:
            if self.speech is not None:
                phraser = Phraser(first_min=6, first_max=40)
                for phrase in phraser.feed(self.speech) + phraser.flush():
                    await self._say(phrase)
            elif self.producer is not None:
                phraser = Phraser()
                async for text in self.producer:
                    for phrase in phraser.feed(text):
                        await self._say(phrase)
                for phrase in phraser.flush():
                    await self._say(phrase)
            else:
                await self._converse()
            async with self.speaking:  # a bridge that is still being synthesized belongs in front of the end marker
                await self.audio.put(None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.session.log("reply failed", type(exc).__name__, str(exc)[:200])
            if not self.terminal and not self.stopped:
                await self._fail()

    async def _converse(self):
        session = self.session
        extra = list(self.extra)
        for round_index in range(TOOL_ROUNDS):
            hand_over = session.can_hand_over(self) and round_index == 0
            tools = session.llm_tools(self)
            messages = context.build(
                session.history,
                session.prefs,
                user_text=self.user_text,
                task=self.task,
                zone=session.zone,
                location=session.location,
                facts=session.history.facts,
                summary=session.history.summary,
                vision_source=self.vision_source,
                images=self.images,
                tools=bool(tools),
                extra=extra,
                skip_item=self.skip_item() if self.skip_item else None,
                language=self.language_hint or session.last_language,
                offline=hand_over,
            )
            phraser = Phraser()
            spoken = ""
            calls = None
            if hand_over:
                # The chat-only model writes its line or two in a fraction of a second. All of it is read before
                # any of it is spoken: if it asks for a hand-over anywhere, the hosted model answers instead.
                async for delta in session.generate(self, messages, tools, round_index):
                    spoken += delta.text
                if not spoken.strip() or declines(spoken):
                    self.route = "T"
                    continue
                for phrase in phraser.feed(spoken) + phraser.flush():
                    await self._say(phrase)
                return
            async for delta in session.generate(self, messages, tools, round_index):
                if delta.text:
                    spoken += delta.text
                    for phrase in phraser.feed(delta.text):
                        await self._say(phrase)
                if delta.tool_calls:
                    calls = delta.tool_calls
            for phrase in phraser.flush():
                await self._say(phrase)
            if not calls:
                return
            message = {"role": "assistant", "content": spoken or None, "tool_calls": []}
            for call in calls:
                call["id"] = call.get("id") or "call_" + secrets.token_hex(8)
                function = {"name": call["name"], "arguments": call["arguments"] or "{}"}
                message["tool_calls"].append({"id": call["id"], "type": "function", "function": function})
            extra.append(message)
            for call in calls:
                result = await session.run_tool(self, call)
                extra.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    async def _say(self, text):
        """Synthesize one phrase and queue its audio. Blocks while too much audio is waiting."""
        text = clean_for_speech(text).strip()
        if not text:
            return
        async with self.speaking:
            await self.space.wait()
            session = self.session
            phrase = Phrase(text, len(self.text), session.rate_ms(text))
            self.text = join(self.text, text)
            phrase.start = len(self.text) - len(text)
            self.phrases.append(phrase)
            self.timeline.setdefault("first_phrase", time.monotonic())
            stream = session.tts.speak(text, self.voice, speed=self.speed or session.speed, style=session.style_for(text))
            self.streams.add(stream)
            try:
                async for pcm in stream:
                    self.timeline.setdefault("first_audio", time.monotonic())
                    duration = len(pcm) / 96
                    phrase.ready_ms += duration
                    self.buffered_ms += duration
                    if self.buffered_ms > MAX_BUFFER_MS:
                        self.space.clear()
                    self.audio.put_nowait((phrase, session.adjust(pcm)))
            finally:
                self.streams.discard(stream)
            phrase.done = True
            if stream.failed:
                raise BrainError("speech synthesis failed")
            session.learn_rate(text, phrase.ready_ms * (self.speed or session.speed))

    async def _play(self):
        """Deliver audio at playback speed, keeping only a small lead ahead of the listener."""
        session = self.session
        await self.released.wait()
        clock = time.monotonic
        number = 0
        try:
            while True:
                item = await self.audio.get()
                if item is None:
                    break
                phrase, pcm = item
                duration = len(pcm) / 96
                self.buffered_ms -= duration
                if self.buffered_ms < MAX_BUFFER_MS / 2:
                    self.space.set()
                delay = self.play_end - clock() - session.lead
                if delay > 0:
                    await asyncio.sleep(delay)
                now = clock()
                if not self.audible:
                    self.audible = True
                    self.first_sent = now
                    self.timeline["audible"] = now
                    session.emit("response.audio.started", **self.ids, kind=self.kind, **self.fields)
                start = max(self.play_end, now)
                self.play_end = start + duration / 1000
                phrase.sent_ms += duration
                self.sent_ms += duration
                number += 1
                position = phrase.start + phrase.position()
                self.sent_chars = max(self.sent_chars, position)
                self.pending.append((str(number), self.sent_chars, duration, start))
                session.emit("output.transcript.updated", **self.ids, text=self.caption(self.sent_chars), **self.fields)
                session.emit_audio({**self.ids, "chunk_id": str(number), "duration_ms": duration}, pcm)
            if not self.audible:
                # Nothing was said (for example a tool call without any words).
                await self._close("completed" if self.calls_made else "failed", quiet=True)
                return
            self.sent_all = True
            self.sent_chars = len(self.text)
            session.emit("output.transcript.done", **self.ids, text=self.text, **self.fields)
            session.emit("response.audio.done", **self.ids)
            self.sent.set()
            # The listener still has to play what was delivered.
            remaining = max(0.0, self.play_end - clock())
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.finished.wait(), remaining + 6.0)
            self.heard_chars, self.heard_ms = len(self.text), self.sent_ms
            await self._close("completed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            session.log("playback failed", type(exc).__name__, str(exc)[:200])
            if not self.terminal:
                await self._fail()

    def caption(self, chars):
        """Text up to `chars`, cut at a word boundary for Latin scripts."""
        text = self.text[:chars]
        if chars < len(self.text) and text and text[-1].isascii() and text[-1].isalnum() and self.text[chars].isalnum():
            cut = text.rfind(" ")
            text = text[: cut + 1] if cut > 0 else text
        return text

    def recent_text(self, chars=60):
        """What the listener is hearing about now (for echo detection)."""
        return self.text[max(0, self.sent_chars - chars) : self.sent_chars + 8]

    # ---- playback receipts -------------------------------------------
    def receipt(self, frame):
        action = frame["action"]
        if action == "playback.chunk.completed":
            if self.pending and self.pending[0][0] == frame.get("chunk_id"):
                _, chars, duration, _ = self.pending.popleft()
                self.heard_chars = max(self.heard_chars, chars)
                self.heard_ms += duration
        elif action == "playback.completed":
            if self.sent_all:
                self.pending.clear()
                self.finished.set()
        elif action == "playback.stopped":
            played = float(frame.get("played_audio_ms") or 0)
            if self.pending and played > 0:
                _, chars, duration, _ = self.pending[0]
                share = min(1.0, played / max(duration, 1.0))
                self.heard_chars += round((chars - self.heard_chars) * share)
                self.heard_ms += min(played, duration)
            self.stop_receipt.set()

    def _estimate_heard(self):
        """Without receipts, fall back to the delivery clock."""
        now = time.monotonic()
        for _, chars, duration, start in self.pending:
            end = start + duration / 1000
            if end <= now:
                self.heard_chars = max(self.heard_chars, chars)
                self.heard_ms += duration
            elif start < now:
                share = (now - start) / max(end - start, 1e-3)
                self.heard_chars += round((chars - self.heard_chars) * share)
                self.heard_ms += duration * share
                break
            else:
                break

    # ---- endings -----------------------------------------------------
    def stop(self, reason="speech"):
        """Stop talking now. Safe to call from the audio path; the terminal event follows."""
        if self.stopped or self.terminal:
            return
        self.stopped = True
        for task in self.tasks:
            task.cancel()
        for stream in list(self.streams):
            stream.cancel()
        for future in self.calls.values():
            if not future.done():
                future.cancel()
        self.session.spawn(self._terminate(reason))

    async def _terminate(self, reason):
        session = self.session
        if not self.created:
            self.terminal = True
            self.ended.set()
            self.sent.set()
            session.reply_done(self)
            return
        if not self.audible:
            await self._close("aborted", quiet=True)
            return
        session.emit("response.audio.stop", **self.ids, reason=reason)
        if session.playback == "client" and not self.sent_all_heard():
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stop_receipt.wait(), 0.6)
        if not self.stop_receipt.is_set():
            self._estimate_heard()
        heard = self.caption(min(self.heard_chars, len(self.text))).strip()
        data = {**self.ids, "text": heard, "reason": reason}
        if heard and self.remember:
            self.item_id = session.history.write("assistant", heard, status="incomplete")["id"]
            data["item_id"] = self.item_id
        self.status = "interrupted"
        self.terminal = True
        session.emit("response.interrupted", **data)
        self.ended.set()
        self.sent.set()
        session.reply_done(self)

    def sent_all_heard(self):
        return self.sent_all and not self.pending

    async def _close(self, status, quiet=False):
        if self.terminal:
            return
        self.terminal, self.status = True, status
        data = {**self.ids, "status": status}
        if status == "completed" and self.text.strip() and self.remember:
            self.item_id = self.session.history.write("assistant", self.text.strip())["id"]
            data["item_id"] = self.item_id
        if self.created:
            self.session.emit("response.ended", **data)
        self.ended.set()
        self.sent.set()
        self.session.reply_done(self)

    async def _fail(self):
        for task in self.tasks:
            if task is not asyncio.current_task():
                task.cancel()
        for stream in list(self.streams):
            stream.cancel()
        if self.audible:
            self.session.emit("response.audio.stop", **self.ids, reason="failed")
            self._estimate_heard()
            heard = self.caption(min(self.heard_chars, len(self.text))).strip()
            self.terminal, self.status = True, "failed"
            data = {**self.ids, "text": heard, "reason": "failed"}
            if heard and self.remember:
                data["item_id"] = self.session.history.write("assistant", heard, status="incomplete")["id"]
            self.session.emit("response.interrupted", **data)
            self.ended.set()
            self.sent.set()
            self.session.reply_done(self)
        else:
            if not self.released.is_set():
                self.terminal = True
                self.status = "failed"
                self.ended.set()
                self.sent.set()
                self.session.reply_done(self)
            else:
                await self._close("failed")

    # ---- client tools ------------------------------------------------
    def wait_for_call(self, call_id):
        future = self.calls[call_id] = asyncio.get_running_loop().create_future()
        return future

    def language(self):
        return detect_language(self.text or self.user_text or "")

    def _spoken_language(self):
        """The language this reply is going to be in, before any of it exists."""
        session = self.session
        fixed = session.prefs.reply_language
        if fixed and fixed != "auto":
            return fixed
        if self.language_hint or session.last_language:
            return self.language_hint or session.last_language
        asked = [item["content"] for item in session.history.items.values() if item["role"] == "user"]
        return detect_language(self.user_text or (asked[-1] if asked else ""))


def tool_result_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
