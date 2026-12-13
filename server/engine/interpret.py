"""Streaming simultaneous interpretation: one speaker, translated while they are still talking.

The recognizer's hypothesis grows as the speaker talks. Its early part is stable
(only the newest few tokens can still change), so every time the stable part
reaches a clause boundary the new clause is translated and spoken right away.
A long sentence therefore produces several translated segments, the first of
them well before the sentence ends. When the speaker pauses, the remainder is
translated.

Nothing answers the speaker: questions are translated, never replied to.
"""

import asyncio
import json
import re
import time
from collections import deque

from . import prompts
from .brain import BrainError
from .reply import Reply
from .session import CANDIDATE_MS, FRAME_MS, PARTIAL_MS, Hearing, LiveSession, _common_prefix
from .text import LANGUAGE_NAMES, detect_language, spoken_language, spoken_length, squash

END_MS = 480  # silence that closes a source segment
MIN_UNITS = 5  # smallest clause worth speaking on its own
FORCE_UNITS = 22  # translate a long unpunctuated run anyway
TAIL_CHARS = {"wide": 6, "latin": 14}  # newest characters that may still change
BOUNDARY = re.compile(r"[，,。.!！?？；;：:、]")
VOICE_FOR = {"zh": "xiaoya"}


class Segment:
    def __init__(self, turn, text, start_ms, end_ms, final):
        self.turn, self.text, self.start_ms, self.end_ms, self.final = turn, text, start_ms, end_ms, final


class Interpreter(LiveSession):
    def __init__(self, *, plan, **dependencies):
        super().__init__(**dependencies)
        self.source, self.target, self.both, voice = plan
        self.interpretation = plan
        self.custom_voice = voice
        self.pending = deque()  # prepared translations waiting for their turn to play
        self.previous = deque(maxlen=3)  # recent (source, translation) pairs for consistency
        self.player = None

    # ---- microphone --------------------------------------------------
    def _frame(self, frame, prob):
        self.clock_ms += FRAME_MS
        hearing = self.hearing
        if hearing is None:
            self.preroll.append(frame)
            self.onset.append(prob >= self.vad_on)
            if sum(self.onset) >= 3:
                self.onset.clear()
                self.number += 1
                hearing = self.hearing = Hearing(str(self.number), barge=False)
                hearing.start_ms = max(0, self.clock_ms - len(self.preroll) * FRAME_MS)
                hearing.done = 0  # characters of the hypothesis already sent to translation
                hearing.done_text = ""
                self.asr.open(hearing.key)
                for old in self.preroll:
                    self.asr.feed(old)
                    hearing.ms += FRAME_MS
                self.preroll.clear()
                self.emit("input.speech.started", turn=hearing.key)
            return
        self.asr.feed(frame)
        hearing.ms += FRAME_MS
        hearing.silence_ms = 0 if prob >= self.vad_off else hearing.silence_ms + FRAME_MS
        if hearing.silence_ms >= END_MS or hearing.ms >= 40000:
            self.hearing = None  # new speech starts a new segment while this one is finalized
            self.spawn(self._finish(hearing))
        elif not hearing.decoding and hearing.silence_ms < CANDIDATE_MS and hearing.ms - hearing.decoded_ms >= PARTIAL_MS:
            self.spawn(self._hypothesis(hearing))

    def reset_mic(self):
        hearing, self.hearing = self.hearing, None
        if hearing is not None:
            self.spawn(self._finish(hearing))
        self.tail.clear()
        self.preroll.clear()
        self.onset.clear()

    async def _hypothesis(self, hearing):
        hearing.decoding = True
        covered = hearing.ms
        try:
            result = await self.asr.decode(hearing.key)
        finally:
            hearing.decoding = False
        if result is None or hearing.final:
            return
        hearing.decoded_ms = covered
        text = result.get("text", "")
        if not text:
            return
        previous, hearing.text = hearing.text, text
        hearing.language = spoken_language(result.get("language") or hearing.language, text)
        stable = self._stable(previous, text)
        self.emit(
            "input.transcript.updated", turn=hearing.key, text=text, stable_text=stable, audio_start_ms=hearing.start_ms
        )
        self._dispatch(hearing, stable, final=False)

    @staticmethod
    def _stable(previous, text):
        """The part of the hypothesis that can no longer change."""
        wide = detect_language(text) in ("zh", "ja", "ko")
        keep = max(0, len(text) - TAIL_CHARS["wide" if wide else "latin"])
        return _common_prefix(previous, text)[:keep] if previous else ""

    async def _finish(self, hearing):
        hearing.final = True
        result = await self.asr.decode(hearing.key, final=True, timeout=3.0)
        self.asr.drop(hearing.key)
        text = (result or {}).get("text", "").strip() or hearing.text
        hearing.language = spoken_language((result or {}).get("language") or hearing.language, text)
        end_ms = hearing.start_ms + hearing.ms - hearing.silence_ms
        self.emit("input.speech.stopped", turn=hearing.key)
        if not squash(text):
            return
        hearing.text = text
        self.emit(
            "input.transcript.done", turn=hearing.key, text=text, audio_start_ms=hearing.start_ms, audio_end_ms=end_ms
        )
        self._dispatch(hearing, text, final=True)

    # ---- segmentation ------------------------------------------------
    def _dispatch(self, hearing, stable, final):
        """Send every finished clause of the stable text to translation."""
        if not stable.startswith(hearing.done_text):
            # The recognizer revised words that were already translated. Continue after the common part.
            hearing.done = len(_common_prefix(hearing.done_text, stable))
        fresh = stable[hearing.done :]
        if final:
            cut = len(fresh)
        else:
            cut = 0
            for match in BOUNDARY.finditer(fresh):
                if spoken_length(fresh[: match.end()]) >= MIN_UNITS:
                    cut = match.end()
            if not cut and spoken_length(fresh) >= FORCE_UNITS:
                space = fresh.rfind(" ")
                cut = space + 1 if space > 0 else len(fresh)
        clause = fresh[:cut].strip()
        if not squash(clause):
            if final:
                hearing.done, hearing.done_text = len(stable), stable
            return
        total = max(len(stable if final else hearing.text), 1)
        span = hearing.ms - (hearing.silence_ms if final else 0)
        start = hearing.start_ms + round(span * hearing.done / total)
        end = hearing.start_ms + round(span * (hearing.done + cut) / total)
        hearing.done += cut
        hearing.done_text = stable[: hearing.done]
        self._translate(Segment(hearing.key, clause, start, end, final), hearing.language)

    def _direction(self, text, heard):
        """Language pair for this clause: (from, to). None when it is already in the target language."""
        language = heard if heard in LANGUAGE_NAMES else detect_language(text, default=self.source)
        if self.both:
            return (self.target, self.source) if language == self.target else (self.source, self.target)
        if language == self.target and self.source == "auto":
            return None
        return (self.source if self.source != "auto" else language, self.target)

    def _translate(self, segment, heard):
        direction = self._direction(segment.text, heard)
        if direction is None:
            return
        source, target = direction
        fields = {"source_turn": segment.turn, "source_start_ms": segment.start_ms, "source_end_ms": segment.end_ms}
        reply = Reply(
            self,
            segment.turn,
            producer=self._stream(segment, source, target),
            remember=False,
            fields=fields,
        )
        reply.voice = self.custom_voice or VOICE_FOR.get(target, "luna")
        # An interpreter who falls behind speaks faster until caught up.
        reply.speed = min(1.3, 1.0 + 0.1 * len(self.pending))
        reply.segment = segment
        reply.timeline["speech_end"] = time.monotonic()
        self.pending.append(reply.start())
        if self.player is None or self.player.done():
            self.player = self.spawn(self._deliver())

    async def _stream(self, segment, source, target):
        name = lambda code: "自动识别的语言" if code == "auto" else LANGUAGE_NAMES.get(code, code)  # noqa: E731
        system = prompts.INTERPRET_SYSTEM.format(source=name(source), target=name(target))
        case = {
            "previous": [{"source": a, "translation": b} for a, b in self.previous],
            "source": segment.text,
            "incomplete": not segment.final,
        }
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(case, ensure_ascii=False)}]
        # While earlier segments are still being spoken there is time for the stronger hosted model;
        # with nothing queued the local model starts the translation sooner.
        waiting = bool(self.pending) or (self.reply is not None and not self.reply.sent.is_set())
        endpoint = self.brain.cloud if waiting and self.brain.cloud else (self.brain.local or self.brain.cloud)
        translated = ""
        try:
            async for delta in self.brain.stream(endpoint, messages, max_tokens=400, temperature=0.2):
                translated += delta.text
                if delta.text:
                    yield delta.text
        except BrainError:
            other = self.brain.cloud if endpoint is self.brain.local else None
            if other is None or translated:
                raise
            async for delta in self.brain.stream(other, messages, max_tokens=400, temperature=0.2):
                translated += delta.text
                if delta.text:
                    yield delta.text
        self.previous.append((segment.text, translated.strip()))

    async def _deliver(self):
        """Play prepared translations strictly in order, one after another."""
        while self.pending:
            reply = self.pending.popleft()
            self.reply = reply
            reply.release()
            await reply.sent.wait()

    # ---- unused parts of the conversation engine ---------------------
    async def create_response(self, **request):
        raise NotImplementedError

    async def finish(self):
        self.closed = True
        hearing, self.hearing = self.hearing, None
        if hearing is not None and hearing.voiced_ms + hearing.ms > 300:
            await self._finish(hearing)
        deadline = time.monotonic() + 3.0
        while (self.pending or (self.reply is not None and not self.reply.sent.is_set())) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
