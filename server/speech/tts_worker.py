"""GPU speech-synthesis worker.

    python -m server.speech.tts_worker [--port 18782]

One process owns VoxCPM2 (48 kHz, 30 languages, zero-shot voices). The gateway
sends one short phrase per request and receives 80 ms PCM16 chunks as they are
generated, typically 25-40 ms after the request.

Several conversations can speak at once: the model keeps a single set of
key/value caches and a single stateful vocoder, so the worker saves and restores
that state whenever it switches between streams and advances them round-robin,
one 160 ms step at a time. A stream that is far ahead of real time yields to the
others. Requests can be cancelled between steps.

The worker listens on loopback only and requires the shared key in
``run/speech.key``. Text and audio are never written to disk, except reference
clips of voices that a client explicitly registers.
"""

import argparse
import asyncio
import hashlib
import json
import os
import queue
import re
import threading
import time
import wave
from contextlib import suppress
from pathlib import Path

from ..config import DATA, MODELS, VOICES, speech_key
from .stretch import Stretch

PORT = 18782
MODEL = MODELS / "VoxCPM2"
RATE = 48000
STEP = 7680  # samples per model step (160 ms)
CHUNK = 3840  # samples per delivered chunk (80 ms)
TARGET_RMS = 0.085  # speech level after per-voice calibration, about -21 dBFS
QUIET = 0.006  # 10 ms blocks below this level (after calibration) count as silence
LEAD_KEEP = 960  # samples of silence kept before the first sound (20 ms)
TAIL_CLAUSE, TAIL_SENTENCE = 5760, 12480  # silence kept after a clause (120 ms) or a sentence (260 ms)
LEAD_SECONDS = 5.0  # a stream this far ahead of real time lets others go first
CUSTOM = DATA / "voices"
ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def catalog():
    """Built-in voices shipped with the project plus voices registered at run time."""
    voices = []
    index = VOICES / "catalog.json"
    if index.is_file():
        for row in json.loads(index.read_text("utf-8")):
            path = VOICES / (row["id"] + ".wav")
            if path.is_file():
                voices.append({**row, "path": str(path), "builtin": True})
    if CUSTOM.is_dir():
        for meta in sorted(CUSTOM.glob("*.json")):
            with suppress(ValueError, KeyError, OSError):
                row = json.loads(meta.read_text("utf-8"))
                path = CUSTOM / (row["id"] + ".wav")
                if path.is_file():
                    voices.append({**row, "path": str(path), "builtin": False})
    return voices


def speakable(text, style=""):
    """VoxCPM reads a leading parenthesis as a style instruction. Keep that channel for `style` only."""
    text = re.sub(r"[()（）\[\]【】]", "，", text).strip("，, ")
    text = re.sub(r"，{2,}", "，", text)
    style = re.sub(r"[()（）]", "", style).strip()[:120]
    return f"({style}){text}" if style else text


class Stream:
    def __init__(self, number, sink, text, voice, speed, style=""):
        self.number, self.sink, self.text, self.voice, self.speed = number, sink, text, voice, speed
        self.style = style
        self.gain = 1.0
        self.generator = None
        self.kv = None  # saved caches while another stream is active
        self.vae = {}  # vocoder convolution state
        self.started = time.perf_counter()
        self.produced = 0  # samples
        self.cancelled = False
        self.tail = None  # undelivered remainder shorter than one chunk
        self.started_sound = False  # leading silence is dropped until the first sound
        self.held = None  # trailing quiet audio, released only if more sound follows
        self.skipped = None  # leading silence dropped so far
        self.stretch = Stretch(speed, RATE) if abs(speed - 1.0) > 0.02 else None
        self.sentence_end = text.rstrip()[-1:] in "。！？!?….;；"


class _Vocoder:
    """Stands in for VoxCPM's streaming decoder so every stream keeps its own state."""

    def __init__(self, engine, stream):
        self.engine, self.stream = engine, stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def decode_chunk(self, latent):
        shared = self.engine.vae_states
        shared.clear()
        shared.update(self.stream.vae)
        audio = self.engine.model.audio_vae.decode(latent)
        self.stream.vae = dict(shared)
        return audio


class Engine:
    """All model access happens on one thread. Other threads talk to it through `commands`."""

    def __init__(self):
        import numpy as np
        import torch
        from voxcpm import VoxCPM

        self.np, self.torch = np, torch
        os.environ.setdefault("TQDM_DISABLE", "1")
        wrapper = VoxCPM(voxcpm_model_path=str(MODEL), enable_denoiser=False, optimize=True)
        self.model = wrapper.tts_model
        # One permanently installed stateful vocoder. Streams swap its state in and out.
        decoder = self.model.audio_vae.streaming_decode()
        decoder.__enter__()
        self.vae_states = decoder._states
        self.current = None
        self.model.audio_vae.streaming_decode = lambda: _Vocoder(self, self.current)
        self.active = None  # stream whose caches are loaded in the model
        self.voices = {}
        self.caches = {}
        self.gains = {}
        self.commands = queue.Queue()
        self.streams = []
        self.reload_voices()

    # ---- voices ------------------------------------------------------
    def reload_voices(self):
        self.voices = {row["id"]: row for row in catalog()}

    def _voice_cache(self, voice):
        key = voice["id"]
        if key not in self.caches:
            self.caches[key] = self.model.build_prompt_cache(reference_wav_path=voice["path"])
            self.gains[key] = self._calibrate(key)
        return self.caches[key]

    def _calibrate(self, key):
        """Measure this voice's natural level once so every voice plays equally loud."""
        np = self.np
        probe = Stream(-1, None, "", key, 1.0)
        language = self.voices[key].get("language", "zh")
        text = "今天天气不错，我们出去走走吧。" if language == "zh" else "The weather is lovely today, let's go for a walk."
        pieces = [audio for audio in self._generate(probe, text, self.caches[key])]
        if not pieces:
            return 1.0
        audio = np.concatenate(pieces)
        frames = audio[: len(audio) // 480 * 480].reshape(-1, 480)
        level = np.sqrt((frames**2).mean(axis=1))
        voiced = level[level > max(level.max() * 0.1, 1e-4)]
        rms = float(np.sqrt((voiced**2).mean())) if len(voiced) else 0.0
        return float(np.clip(TARGET_RMS / rms, 0.4, 5.0)) if rms > 1e-4 else 1.0

    def register(self, voice_id, name, language, pcm, rate):
        """Store a reference clip (mono PCM16) for zero-shot cloning."""
        np = self.np
        if not ID.fullmatch(voice_id) or voice_id in {v["id"] for v in catalog() if v["builtin"]}:
            raise ValueError("invalid voice id")
        samples = np.frombuffer(pcm, dtype="<i2")
        seconds = len(samples) / rate
        if not 2.0 <= seconds <= 30.0 or rate not in (16000, 24000, 44100, 48000):
            raise ValueError("reference must be 2-30 s of mono PCM16 at 16, 24, 44.1 or 48 kHz")
        peak = float(np.abs(samples).max()) or 1.0
        scaled = (samples.astype(np.float32) * min(4.0, 0.7 * 32767 / peak)).astype("<i2")
        CUSTOM.mkdir(parents=True, exist_ok=True)
        with wave.open(str(CUSTOM / (voice_id + ".wav")), "wb") as handle:
            handle.setparams((1, 2, rate, 0, "NONE", ""))
            handle.writeframes(scaled.tobytes())
        meta = {"id": voice_id, "name": name or voice_id, "language": language or "auto", "created_at": int(time.time())}
        (CUSTOM / (voice_id + ".json")).write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
        self.caches.pop(voice_id, None)
        self.reload_voices()
        self._voice_cache(self.voices[voice_id])
        return meta

    # ---- generation --------------------------------------------------
    def _save(self, stream):
        lm, res = self.model.base_lm.kv_cache, self.model.residual_lm.kv_cache
        a, b = lm.current_length, res.current_length
        stream.kv = (lm.kv_cache[:, :, :, :, :a].clone(), a, res.kv_cache[:, :, :, :, :b].clone(), b)

    def _restore(self, stream):
        lm, res = self.model.base_lm.kv_cache, self.model.residual_lm.kv_cache
        saved_lm, a, saved_res, b = stream.kv
        lm.kv_cache[:, :, :, :, :a] = saved_lm
        lm.current_length = a
        res.kv_cache[:, :, :, :, :b] = saved_res
        res.current_length = b
        stream.kv = None

    def _activate(self, stream):
        if self.active is not stream:
            if self.active is not None and self.active.generator is not None:
                self._save(self.active)
            if stream.kv is not None:
                self._restore(stream)
            self.active = stream
        self.current = stream

    def _open(self, stream, text, cache):
        return self.model._generate_with_prompt_cache(
            target_text=text,
            prompt_cache=cache,
            min_len=2,
            max_len=4096,
            inference_timesteps=10,
            cfg_value=2.0,
            retry_badcase=False,
            streaming=True,
        )

    def _generate(self, stream, text, cache):
        """Run one phrase to completion on this thread (calibration and voice checks)."""
        stream.generator = self._open(stream, text, cache)
        self._activate(stream)
        try:
            for audio, _, _ in stream.generator:
                yield audio.squeeze(0).float().numpy()
        finally:
            stream.generator = None
            if self.active is stream:
                self.active = None

    def _step(self, stream):
        """Advance one stream by one model step. Returns float32 audio or None when finished."""
        if stream.generator is None:
            voice = self.voices.get(stream.voice) or next(iter(self.voices.values()))
            cache = self._voice_cache(voice)  # the first use of a voice also calibrates its level
            stream.gain = self.gains.get(voice["id"], 1.0)
            stream.generator = self._open(stream, speakable(stream.text, stream.style), cache)
        self._activate(stream)
        try:
            audio, _, _ = next(stream.generator)
        except StopIteration:
            return None
        return audio.squeeze(0).float().numpy()

    def _finish(self, stream):
        if stream.generator is not None:
            with suppress(Exception):
                stream.generator.close()
        stream.generator = None
        if self.active is stream:
            self.active = None
        if stream in self.streams:
            self.streams.remove(stream)

    def _shape(self, stream, audio, last):
        """Drop the model's leading silence and keep only a short, even pause after each phrase.

        The synthesizer pads phrases with about a quarter of a second of silence on
        both sides. Left in, that delays the first word and puts half-second holes
        between the phrases of one reply. Pauses inside a phrase are untouched.
        """
        np = self.np
        if stream.held is not None:
            audio = np.concatenate([stream.held, audio])
            stream.held = None

        def loud_blocks(samples):
            blocks = len(samples) // 480
            if not blocks:
                return np.zeros(0, dtype=np.int64)
            level = np.sqrt((samples[: blocks * 480].reshape(-1, 480) ** 2).mean(axis=1))
            return np.flatnonzero(level >= QUIET)

        loud = loud_blocks(audio)
        if not stream.started_sound:
            if not len(loud):
                if last:  # nothing ever rose above the floor: deliver it as it is rather than nothing
                    return np.concatenate([stream.skipped, audio]) if stream.skipped is not None else audio
                stream.skipped = audio if stream.skipped is None else np.concatenate([stream.skipped, audio])[-RATE:]
                return audio[:0]
            audio = audio[max(0, loud[0] * 480 - LEAD_KEEP) :]
            stream.started_sound, stream.skipped = True, None
            loud = loud_blocks(audio)
        if len(loud):
            cut = (loud[-1] + 1) * 480
            out, stream.held = audio[:cut], audio[cut:]
        else:
            out, stream.held = audio[:0], audio  # an internal pause, or the end of the phrase
        if last:
            keep = TAIL_SENTENCE if stream.sentence_end else TAIL_CLAUSE
            tail = stream.held[:keep]
            if len(tail) < keep:
                tail = np.concatenate([tail, np.zeros(keep - len(tail), np.float32)])
            out, stream.held = np.concatenate([out, tail]), None
        return out

    def _emit(self, stream, audio, last=False):
        np = self.np
        audio = self._shape(stream, audio * stream.gain, last)
        if stream.stretch is not None:
            audio = stream.stretch.feed(audio, last)
        # Soft limit instead of clipping. Rare generation spikes stay harmless.
        over = np.abs(audio) > 0.8
        if over.any():
            audio = np.where(over, np.sign(audio) * (0.8 + 0.19 * np.tanh((np.abs(audio) - 0.8) / 0.19)), audio)
        if stream.tail is not None:
            audio = np.concatenate([stream.tail, audio])
            stream.tail = None
        usable = len(audio) if last else len(audio) // CHUNK * CHUNK
        if usable < len(audio):
            stream.tail = audio[usable:]
        pcm = (audio[:usable] * 32767.0).astype("<i2")
        header = stream.number.to_bytes(4, "little")
        for offset in range(0, len(pcm), CHUNK):
            stream.sink(header + pcm[offset : offset + CHUNK].tobytes())
        stream.produced += usable

    def loop(self):
        torch = self.torch
        while True:
            try:
                command = self.commands.get(timeout=None if not self.streams else 0)
            except queue.Empty:
                command = None
            if command is not None:
                self._command(command)
                continue
            now = time.perf_counter()
            ready = [s for s in self.streams if s.produced / RATE - (now - s.started) < LEAD_SECONDS]
            if not ready:
                time.sleep(0.005)
                continue
            for stream in ready:
                if stream.cancelled:
                    self._finish(stream)
                    continue
                try:
                    with torch.inference_mode():
                        audio = self._step(stream)
                except Exception as exc:
                    self._finish(stream)
                    stream.sink(json.dumps({"op": "error", "n": stream.number, "message": type(exc).__name__}))
                    continue
                if audio is None:
                    self._emit(stream, self.np.zeros(0, self.np.float32), last=True)
                    self._finish(stream)
                    done = {"op": "done", "n": stream.number, "audio_ms": round(stream.produced / 48)}
                    done["gen_ms"] = round((time.perf_counter() - stream.started) * 1000)
                    stream.sink(json.dumps(done))
                else:
                    self._emit(stream, audio)
                if not self.commands.empty():
                    break

    def _command(self, command):
        kind = command[0]
        if kind == "synth":
            self.streams.append(command[1])
        elif kind == "cancel":
            _, sink_id, number = command
            for stream in list(self.streams):
                if id(stream.sink) == sink_id and (number is None or stream.number == number):
                    stream.cancelled = True
        elif kind == "register":
            _, sink, request, pcm = command
            try:
                with self.torch.inference_mode():
                    meta = self.register(request["id"], request.get("name", ""), request.get("language", ""), pcm, request["rate"])
                sink(json.dumps({"op": "registered", "voice": meta}, ensure_ascii=False))
            except Exception as exc:
                sink(json.dumps({"op": "error", "register": request.get("id"), "message": str(exc)[:200]}))
        elif kind == "warm":
            with self.torch.inference_mode():
                for voice in list(self.voices.values()):
                    with suppress(Exception):
                        self._voice_cache(voice)

    def public_voices(self):
        keep = ("id", "name", "language", "gender", "description", "builtin", "created_at")
        return [{k: v[k] for k in keep if k in v} for v in self.voices.values()]


async def main(port):
    from websockets.asyncio.server import serve

    key = speech_key()
    started = time.time()
    engine = Engine()
    engine.commands.put(("warm",))
    worker = threading.Thread(target=engine.loop, name="tts", daemon=True)
    worker.start()
    print(f"tts ready in {time.time() - started:.1f}s voices={len(engine.voices)}", flush=True)
    loop = asyncio.get_running_loop()

    async def handler(ws):
        if ws.request.headers.get("Authorization") != "Bearer " + key:
            await ws.close(code=1008)
            return
        outbox = asyncio.Queue()

        def sink(payload):  # called from the model thread
            loop.call_soon_threadsafe(outbox.put_nowait, payload)

        async def sender():
            while True:
                payload = await outbox.get()
                await ws.send(payload)

        task = asyncio.create_task(sender())
        pending = None
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    if pending is not None:
                        engine.commands.put(("register", sink, pending, message))
                        pending = None
                    continue
                request = json.loads(message)
                op = request.get("op")
                if op == "synth":
                    text = str(request.get("text", "")).strip()[:600]
                    if not text:
                        sink(json.dumps({"op": "done", "n": request.get("n"), "audio_ms": 0, "gen_ms": 0}))
                        continue
                    speed = min(1.6, max(0.5, float(request.get("speed", 1))))
                    stream = Stream(int(request["n"]), sink, text, request.get("voice", ""), speed, str(request.get("style", "")))
                    engine.commands.put(("synth", stream))
                elif op == "cancel":
                    engine.commands.put(("cancel", id(sink), request.get("n")))
                elif op == "voices":
                    await ws.send(json.dumps({"op": "voices", "voices": engine.public_voices()}, ensure_ascii=False))
                elif op == "register":
                    pending = request
                elif op == "ping":
                    await ws.send(json.dumps({"op": "pong", "streams": len(engine.streams)}))
        except Exception:
            pass
        finally:
            engine.commands.put(("cancel", id(sink), None))
            task.cancel()

    async with serve(handler, "127.0.0.1", port, max_size=8 << 20, compression=None, ping_interval=None):
        print(f"tts listening on 127.0.0.1:{port}", flush=True)
        await asyncio.Future()


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    asyncio.run(main(parser.parse_args().port))
