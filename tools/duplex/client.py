"""Real-time wire client for any endpoint that speaks the Live protocol.

The client behaves like a careful application: it streams microphone PCM on a
20 ms clock (silence included), plays downlink audio on a virtual 48 kHz device,
acknowledges playback at the playhead and honours stop requests. Everything it
sends and receives is timestamped on one monotonic clock so that latency,
overlap and heard-text can be measured the same way for every system.
"""

import asyncio
import json
import time
from contextlib import suppress
from dataclasses import dataclass, field

import numpy as np
from websockets.asyncio.client import connect

FRAME = 640  # 20 ms of 16 kHz mono PCM16
PERIOD = 0.020
OUT_RATE = 48000
AUDIBLE_RMS = 180  # of 32768, about -45 dBFS


@dataclass
class Chunk:
    run: str
    turn: str
    chunk: str
    received: float
    start: float
    end: float
    pcm: bytes
    stopped: float | None = None  # playback cut at this time

    @property
    def heard_end(self):
        return self.end if self.stopped is None else max(self.start, min(self.end, self.stopped))


@dataclass
class Utterance:
    label: str
    start: float
    end: float
    seconds: float


@dataclass
class Trace:
    name: str = ""
    epoch: float = field(default_factory=time.perf_counter)
    events: list = field(default_factory=list)  # (t, direction, action, data)
    chunks: list = field(default_factory=list)
    utterances: list = field(default_factory=list)
    rtt: list = field(default_factory=list)
    kinds: dict = field(default_factory=dict)  # run -> speech | backchannel
    stops: dict = field(default_factory=dict)  # run -> time audio.stop arrived
    completed: dict = field(default_factory=dict)  # run -> time playback finished
    usage: dict = field(default_factory=dict)

    def rel(self, t):
        return None if t is None else round((t - self.epoch) * 1000)

    def find(self, action, after=0.0, **match):
        for t, direction, name, data in self.events:
            if direction == "in" and name == action and t >= after:
                if all(data.get(k) == v for k, v in match.items()):
                    return t, data
        return None

    def all(self, action, after=0.0):
        return [(t, d) for t, way, name, d in self.events if way == "in" and name == action and t >= after]

    def runs(self, *, include_backchannel=False):
        seen = []
        for chunk in self.chunks:
            if chunk.run not in seen and (include_backchannel or self.kinds.get(chunk.run) != "backchannel"):
                seen.append(chunk.run)
        return seen

    def audible(self, run=None, *, include_backchannel=False):
        """Audible playback intervals [(run, start, end)] in 10 ms blocks, after stops are applied."""
        result = []
        for chunk in self.chunks:
            if run is not None and chunk.run != run:
                continue
            if not include_backchannel and self.kinds.get(chunk.run) == "backchannel":
                continue
            samples = np.frombuffer(chunk.pcm, dtype="<i2").astype(np.float32)
            block = OUT_RATE // 100
            limit = chunk.heard_end
            for offset in range(0, len(samples) - block + 1, block):
                at = chunk.start + offset / OUT_RATE
                if at >= limit:
                    break
                part = samples[offset : offset + block]
                if float(np.dot(part, part)) >= block * AUDIBLE_RMS**2:
                    result.append((chunk.run, at, min(limit, at + 0.01)))
        return result

    def first_audible(self, after=0.0, *, include_backchannel=False):
        for run, start, _ in self.audible(include_backchannel=include_backchannel):
            if start >= after:
                return run, start
        return None

    def last_audible(self, run):
        blocks = self.audible(run, include_backchannel=True)
        return blocks[-1][2] if blocks else None

    def transcript(self, run):
        text = ""
        for _, way, name, data in self.events:
            if way == "in" and data.get("run_id") == run:
                if name.startswith("output.transcript.") or name == "response.interrupted":
                    if isinstance(data.get("text"), str):
                        text = data["text"]
        return text

    def turn_texts(self):
        """Final text per user turn, with later revisions applied."""
        texts = {}
        for _, way, name, data in self.events:
            if way == "in" and name in ("input.transcript.done", "input.transcript.revised"):
                texts[data.get("turn", len(texts))] = data.get("text", "")
        return texts

    def user_texts(self):
        return list(self.turn_texts().values())

    def waveform(self, until=None):
        """What a listener would have heard, for audit and listening tests."""
        until = until or max((c.heard_end for c in self.chunks), default=self.epoch)
        out = np.zeros(max(1, round((until - self.epoch) * OUT_RATE)), dtype=np.int16)
        for chunk in self.chunks:
            samples = np.frombuffer(chunk.pcm, dtype="<i2")
            keep = round((chunk.heard_end - chunk.start) * OUT_RATE)
            pos = round((chunk.start - self.epoch) * OUT_RATE)
            n = min(len(samples), keep, len(out) - pos)
            if n > 0 and pos >= 0:
                out[pos : pos + n] = samples[:n]
        return out

    def summary_events(self, skip=("response.audio.context", "pong", "output.transcript.updated")):
        return [
            {"t": self.rel(t), "way": way, "action": name, "data": data}
            for t, way, name, data in self.events
            if name not in skip
        ]


class LiveClient:
    def __init__(self, url, *, headers=None, subprotocols=None, name="", tagged=False, playback="client"):
        self.url, self.headers, self.subprotocols = url, headers or {}, subprotocols
        self.tagged, self.playback = tagged, playback
        self.trace = Trace(name=name)
        self.ws = None
        self.session_id = None
        self.mic = False
        self._speech = bytearray()
        self._pending = None  # audio context awaiting its binary frame
        self._queue_end = 0.0
        self._done = {}  # run -> ids once audio.done arrived
        self._tasks = []
        self._waiters = []
        self._utterance = None
        self._closed = asyncio.Event()
        self.error = None
        self.connect_ms = None
        self.sent_frames = 0
        self.max_late = 0.0

    # ---- connection -------------------------------------------------
    async def __aenter__(self):
        started = time.perf_counter()
        self.ws = await connect(
            self.url,
            additional_headers=self.headers,
            subprotocols=self.subprotocols,
            proxy=None,
            compression=None,
            open_timeout=20,
            close_timeout=2,
            max_size=16 << 20,
        )
        self._tasks = [asyncio.create_task(self._receive()), asyncio.create_task(self._clock())]
        self.trace.epoch = time.perf_counter()
        self._mark = started
        return self

    async def __aexit__(self, *exc):
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        with suppress(Exception):
            await self.ws.close()

    async def send(self, action, **fields):
        frame = {"action": action, **fields}
        self.trace.events.append((time.perf_counter(), "out", action, fields))
        await self.ws.send(json.dumps(frame, ensure_ascii=False))

    async def attach(self, **options):
        await self.send("attach_session", **options)
        _, data = await self.wait("session_attached", timeout=40)
        self.session_id = data.get("session_id")
        self.connect_ms = round((time.perf_counter() - self._mark) * 1000)
        self._tasks.append(asyncio.create_task(self._pinger()))
        return data

    async def update(self, **session):
        await self.send("session.update", session=session)
        _, data = await self.wait("session.updated", timeout=20)
        if data.get("error"):
            raise RuntimeError(f"session.update rejected: {data['error']}")
        return data

    async def media(self, **settings):
        if self.tagged:
            await self.send("media.mode", binary_protocol="tagged-v1")
        await self.send("media.configure", **settings)
        _, data = await self.wait("media.configured", timeout=20)
        if data.get("error"):
            raise RuntimeError(f"media.configure rejected: {data['error']}")
        self.playback = data.get("playback", self.playback)
        return data

    async def microphone(self, enabled=True):
        await self.send("mic_state", enabled=enabled)
        self.mic = enabled

    async def close(self, wait=5.0, **fields):
        with suppress(Exception):
            await self.send("session.close", **fields)
            await asyncio.wait_for(self._closed.wait(), wait)

    # ---- waiting ----------------------------------------------------
    async def wait(self, action, timeout=30.0, after=None, **match):
        """Wait for an inbound event (also satisfied by one that already arrived after `after`)."""
        if after is not None and (hit := self.trace.find(action, after=after, **match)):
            return hit
        future = asyncio.get_running_loop().create_future()
        waiter = (action, match, future)
        self._waiters.append(waiter)
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            with suppress(ValueError):
                self._waiters.remove(waiter)

    async def until(self, predicate, timeout=30.0, poll=0.01):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if self.error:
                raise RuntimeError(f"server error: {self.error}")
            value = predicate()
            if value:
                return value
            await asyncio.sleep(poll)
        return None

    async def sleep(self, seconds):
        await asyncio.sleep(seconds)

    # ---- microphone -------------------------------------------------
    async def say(self, pcm, label="", wait=True):
        """Queue speech on the mic clock. Returns the utterance once the last sample is sent."""
        while self._speech:  # never overlap two scripted utterances
            await asyncio.sleep(0.005)
        done = asyncio.get_running_loop().create_future()
        self._utterance = [label, None, len(pcm) / 32000, done]
        self._speech.extend(pcm)
        return await done if wait else done

    async def _clock(self):
        due = time.perf_counter() + PERIOD
        while True:
            await asyncio.sleep(max(0, due - time.perf_counter()))
            now = time.perf_counter()
            self.max_late = max(self.max_late, now - due)
            due += PERIOD
            if now - due > 0.5:  # never burst after a stall
                due = now + PERIOD
            await self._player_tick(now)
            if not self.mic:
                continue
            frame = bytes(self._speech[:FRAME])
            del self._speech[:FRAME]
            if frame and self._utterance and self._utterance[1] is None:
                self._utterance[1] = now
            if self._utterance and self._utterance[1] is not None and not self._speech:
                label, start, seconds, done = self._utterance
                self._utterance = None
                end = now + PERIOD * len(frame) / FRAME
                item = Utterance(label, start, end, seconds)
                self.trace.utterances.append(item)
                if not done.done():
                    done.set_result(item)
            payload = frame.ljust(FRAME, b"\0")
            try:
                await self.ws.send(b"\0" + payload if self.tagged else payload)
                self.sent_frames += 1
            except Exception:
                return

    async def _pinger(self):
        while True:
            with suppress(Exception):
                await self.ws.send(json.dumps({"action": "ping", "timestamp": time.perf_counter()}))
            await asyncio.sleep(2.0)

    # ---- downlink ---------------------------------------------------
    async def _receive(self):
        try:
            async for packet in self.ws:
                now = time.perf_counter()
                if isinstance(packet, bytes):
                    self._audio(packet, now)
                    continue
                frame = json.loads(packet)
                action, data = frame.get("action"), frame.get("data") or {}
                if action == "pong":
                    sent = data.get("client_timestamp")
                    if isinstance(sent, (int, float)):
                        self.trace.rtt.append((now - sent) * 1000)
                    continue
                self.trace.events.append((now, "in", action, data))
                await self._event(action, data, now)
                for waiter in list(self._waiters):
                    name, match, future = waiter
                    if name == action and not future.done() and all(data.get(k) == v for k, v in match.items()):
                        future.set_result((now, data))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # connection dropped
            self.error = self.error or type(exc).__name__
        finally:
            self._closed.set()

    def _audio(self, pcm, now):
        context, self._pending = self._pending, None
        if not context or not pcm or len(pcm) % 2:
            return
        run = context["run_id"]
        if run in self.trace.stops:
            return
        start = max(now + 0.005, self._queue_end)
        end = start + len(pcm) / (2 * OUT_RATE)
        self._queue_end = end
        self.trace.chunks.append(
            Chunk(run, context.get("turn_id", ""), context.get("chunk_id", ""), now, start, end, pcm)
        )

    async def _event(self, action, data, now):
        run = data.get("run_id")
        if action in ("response.created", "response.audio.started") and run:
            self.trace.kinds.setdefault(run, data.get("kind", "speech"))
            if data.get("kind") == "backchannel":
                self.trace.kinds[run] = "backchannel"
        elif action == "response.audio.context":
            self._pending = data
        elif action == "response.audio.done" and run not in self.trace.stops:
            self._done[run] = {"run_id": run, "turn_id": data.get("turn_id", "")}
        elif action == "response.audio.stop" and run not in self.trace.stops:
            self.trace.stops[run] = now
            self._done.pop(run, None)
            played = 0
            for chunk in self.trace.chunks:
                if chunk.run != run or chunk.end <= now:
                    continue
                if chunk.start <= now and not played:
                    played = int(1000 * (now - chunk.start))
                chunk.stopped = now
            # Later runs may start immediately. Free the device queue.
            self._queue_end = max(
                [now] + [c.heard_end for c in self.trace.chunks if c.run != run and c.end > now]
            )
            if self.playback == "client":
                ids = {"run_id": run, "turn_id": data.get("turn_id", "")}
                await self.send("playback.stopped", **ids, played_audio_ms=played)
        elif action == "session.closed":
            self.trace.usage = data.get("usage") or {}
            self._closed.set()
        elif action == "error":
            self.error = (data.get("error") or {}).get("code", "error")

    async def _player_tick(self, now):
        if self.playback != "client":
            for run in list(self._done):
                if not any(c.run == run and c.end > now for c in self.trace.chunks):
                    self.trace.completed[run] = now
                    del self._done[run]
            return
        for chunk in self.trace.chunks:
            if chunk.end <= now and chunk.stopped is None and not getattr(chunk, "acked", False):
                chunk.acked = True
                with suppress(Exception):
                    await self.send(
                        "playback.chunk.completed", run_id=chunk.run, turn_id=chunk.turn, chunk_id=chunk.chunk
                    )
        for run, ids in list(self._done.items()):
            if not any(c.run == run and c.end > now for c in self.trace.chunks):
                del self._done[run]
                self.trace.completed[run] = now
                with suppress(Exception):
                    await self.send("playback.completed", **ids)

    # ---- camera ------------------------------------------------------
    async def camera(self, picture, seconds, fps=4, source="camera"):
        """Stream a still picture (PIL image) as VP8 for `seconds`. The scene can be changed between calls."""
        import av

        if getattr(self, "_encoder", None) is None:
            encoder = av.CodecContext.create("libvpx", "w")
            encoder.width, encoder.height, encoder.pix_fmt = picture.width, picture.height, "yuv420p"
            encoder.framerate, encoder.bit_rate = fps, 600_000
            encoder.options = {"deadline": "realtime", "lag-in-frames": "0", "cpu-used": "8"}
            self._encoder, self._frames = encoder, 0
            await self.send("video.state", source=source, enabled=True)
        tag = b"\x05" if source == "camera" else b"\x06"
        frame = av.VideoFrame.from_image(picture).reformat(format="yuv420p")
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            frame.pts = self._frames
            self._frames += 1
            for packet in self._encoder.encode(frame):
                stamp = (self.sent_frames * 320 + 1).to_bytes(8, "little")  # capture time on the 16 kHz microphone clock
                await self.ws.send(tag + stamp + (b"\x01" if packet.is_keyframe else b"\x00") + bytes(packet))
            await asyncio.sleep(1 / fps)

    # ---- helpers for scenarios --------------------------------------
    async def wait_reply_started(self, after, timeout=15.0):
        """First audible non-backchannel audio that plays after `after`."""
        return await self.until(lambda: self.trace.first_audible(after), timeout)

    async def wait_reply_finished(self, run, timeout=60.0):
        """Playback finished or stopped, and the server reported the reply's terminal state."""
        done = await self.until(lambda: self.trace.completed.get(run) or self.trace.stops.get(run), timeout)
        # Captions follow the playhead. Give the terminal event a moment so the text is final.
        await self.until(lambda: self._terminal(run), 3.0)
        return done

    async def wait_quiet(self, seconds=1.2, timeout=60.0):
        """Until no assistant audio has been playing or pending for `seconds`."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            now = time.perf_counter()
            last = max((c.heard_end for c in self.trace.chunks), default=0.0)
            busy = any(
                way == "in" and name == "response.created" and not self._terminal(data.get("run_id"))
                for _, way, name, data in self.trace.events
            )
            if not busy and now - last >= seconds:
                return True
            await asyncio.sleep(0.02)
        return False

    def _terminal(self, run):
        return any(
            way == "in" and data.get("run_id") == run and name in ("response.ended", "response.interrupted")
            for _, way, name, data in self.trace.events
        )

    def median_rtt(self):
        values = sorted(self.trace.rtt)
        return round(values[len(values) // 2], 1) if values else None
