"""GPU speech-recognition worker.

    python -m server.speech.asr_worker [--port 18781]

One process owns the recognizer (Qwen3-ASR) and the prosodic end-of-turn model
(Smart Turn). The gateway streams microphone PCM for the utterance in progress
and asks for hypotheses whenever it needs one:

* ``decode``  reuses the stable part of the previous hypothesis as a forced
  decoder prefix, so only the newest few tokens are generated. The cost stays
  around 60 ms however long the utterance is.
* ``verify``  re-decodes the whole utterance without a prefix. The gateway uses
  it to publish a correction when early words were misheard.

Audio never touches disk. The worker only listens on loopback and requires the
shared key in ``run/speech.key``.
"""

import argparse
import asyncio
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

from ..config import MODELS, speech_key

PORT = 18781
ASR_MODEL = MODELS / "Qwen3-ASR-1.7B"
TURN_MODEL = MODELS / "smart-turn-v3" / "smart-turn-v3.2-cpu.onnx"
ROLLBACK = 5  # newest tokens that may still change when more audio arrives
SETTLE_BYTES = 48000  # 1.5 s of audio: before that the language label is still a guess and nothing is forced
MAX_SECONDS = 60
TAG = "<asr_text>"

LANGUAGE_CODES = {
    "chinese": "zh", "english": "en", "japanese": "ja", "korean": "ko", "german": "de", "french": "fr",
    "spanish": "es", "russian": "ru", "italian": "it", "portuguese": "pt", "turkish": "tr", "greek": "el",
    "indonesian": "id", "malay": "ms", "cantonese": "yue", "arabic": "ar", "thai": "th", "vietnamese": "vi",
    "hindi": "hi", "dutch": "nl", "swedish": "sv", "danish": "da", "finnish": "fi", "polish": "pl",
    "czech": "cs", "filipino": "fil", "persian": "fa", "hungarian": "hu", "macedonian": "mk", "romanian": "ro",
}  # fmt: skip
LANGUAGE_NAMES = {code: name.capitalize() for name, code in LANGUAGE_CODES.items()}


def split_hypothesis(raw):
    """'language Chinese<asr_text>你好' -> ('zh', '你好'). Unknown or empty audio gives ('', '')."""
    if TAG not in raw:
        return "", raw.strip()
    head, text = raw.split(TAG, 1)
    name = head.replace("language", "").strip().lower()
    if name in ("none", ""):
        return "", text.strip()
    return LANGUAGE_CODES.get(name, name[:12]), text.strip()


class Recognizer:
    """Greedy decoding with an optional forced prefix. One call at a time (GPU thread)."""

    def __init__(self, path=ASR_MODEL):
        import numpy as np
        import torch
        from qwen_asr import Qwen3ASRModel

        self.np, self.torch = np, torch
        wrapper = Qwen3ASRModel.from_pretrained(
            str(path), dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=256
        )
        self.wrapper = wrapper
        self.processor = wrapper.processor
        self.net = wrapper.model
        self.thinker = self.net.thinker
        self.tokenizer = self.processor.tokenizer
        self.eos = {
            self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
            self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        }
        self._prompts = {}
        silence = np.zeros(16000, np.float32)
        for _ in range(3):  # allocate CUDA kernels and caches before the first caller
            self.decode(silence)

    def _prompt(self, context):
        if context not in self._prompts:
            if len(self._prompts) > 64:
                self._prompts.clear()
            self._prompts[context] = self.wrapper._build_text_prompt(context=context, force_language=None)
        return self._prompts[context]

    def decode(self, wav, prefix="", context="", max_new=200):
        """Return the raw hypothesis ('language X<asr_text>...') for float32 16 kHz mono audio."""
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor(
                text=[self._prompt(context) + prefix], audio=[wav], return_tensors="pt", padding=True
            )
            out = self.thinker(
                input_ids=inputs["input_ids"].to("cuda"),
                input_features=inputs["input_features"].to("cuda").to(self.net.dtype),
                feature_attention_mask=inputs["feature_attention_mask"].to("cuda"),
                use_cache=True,
            )
            past = out.past_key_values
            token = out.logits[:, -1].argmax(-1)
            tokens = []
            for _ in range(max_new):
                value = token.item()
                if value in self.eos:
                    break
                tokens.append(value)
                out = self.thinker(input_ids=token[:, None], past_key_values=past, use_cache=True)
                past = out.past_key_values
                token = out.logits[:, -1].argmax(-1)
        return prefix + self.tokenizer.decode(tokens, skip_special_tokens=False)

    def stable_prefix(self, raw, rollback=ROLLBACK):
        """Everything except the newest tokens of a previous hypothesis, ready to be forced."""
        if TAG not in raw:
            return ""
        head, body = raw.split(TAG, 1)
        if "none" in head.lower():
            return ""
        ids = self.tokenizer.encode(body, add_special_tokens=False)
        keep = self.tokenizer.decode(ids[: max(0, len(ids) - rollback)])
        # A cut inside a multi-byte character decodes to U+FFFD. Drop it and let the model redo it.
        return head + TAG + keep.rstrip("�")


class TurnModel:
    """Smart Turn v3: probability that the speaker has finished, from the last 8 s of audio."""

    def __init__(self, path=TURN_MODEL):
        import numpy as np
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.features = WhisperFeatureExtractor(chunk_length=8)
        self(np.zeros(16000, np.float32))

    def __call__(self, wav):
        np = self.np
        window = wav[-128000:]
        window = np.pad(window, (128000 - len(window), 0))
        mel = self.features(window, sampling_rate=16000, return_tensors="np", do_normalize=True)
        logits = self.session.run(None, {"input_features": mel.input_features.astype(np.float32)})[0]
        return float(np.ravel(logits)[0])


class Utterance:
    def __init__(self, key, context=""):
        self.key, self.context = key, context
        self.pcm = bytearray()
        self.raw = ""  # last hypothesis including the language tag
        self.decoded_bytes = 0
        self.queued = None  # newest undelivered decode request
        self.oneshot = False


class Service:
    def __init__(self, recognizer, turn_model=None):
        self.recognizer, self.turn_model = recognizer, turn_model
        self.gpu = ThreadPoolExecutor(1, thread_name_prefix="asr")
        self.cpu = ThreadPoolExecutor(2, thread_name_prefix="turn")
        self.jobs = asyncio.PriorityQueue()
        self.order = 0
        self.stats = {"decodes": 0, "decode_ms": 0.0}

    def samples(self, pcm):
        np = self.recognizer.np
        return np.frombuffer(bytes(pcm), dtype="<i2").astype(np.float32) / 32768.0

    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            _, _, job = await self.jobs.get()
            try:
                await job(loop)
            except Exception as exc:  # one bad request must not stop the worker
                print("asr job failed:", type(exc).__name__, exc, flush=True)

    def submit(self, priority, job):
        self.order += 1
        self.jobs.put_nowait((priority, self.order, job))

    def _decode(self, utt, final, verify):
        wav = self.samples(utt.pcm)
        if len(wav) < 1600:
            return "", "", 0.0
        started = time.perf_counter()
        # A hypothesis made from the first fraction of a second often names the wrong language. Forcing it
        # as a prefix would keep that label for the whole utterance, so short hypotheses are decoded afresh.
        settled = utt.decoded_bytes >= SETTLE_BYTES
        prefix = self.recognizer.stable_prefix(utt.raw) if settled and not verify else ""
        raw = self.recognizer.decode(wav, prefix=prefix, context=utt.context, max_new=256 if final or verify else 96)
        elapsed = (time.perf_counter() - started) * 1000
        self.stats["decodes"] += 1
        self.stats["decode_ms"] += elapsed
        return raw, prefix, elapsed

    async def decode(self, ws, utt, request, loop):
        final, verify = bool(request.get("final")), request.get("op") == "verify"
        size = len(utt.pcm)
        turn = None
        if request.get("turn") and self.turn_model and size >= 6400:
            wav = self.samples(utt.pcm)
            turn = loop.run_in_executor(self.cpu, self.turn_model, wav)
        raw, _, elapsed = await loop.run_in_executor(self.gpu, self._decode, utt, final, verify)
        language, text = split_hypothesis(raw)
        if verify:
            _, previous = split_hypothesis(utt.raw)
            reply = {"op": "verified", "utt": utt.key, "text": text, "language": language, "changed": text != previous}
            if len(utt.pcm) == size:
                utt.raw = raw
        else:
            utt.raw, utt.decoded_bytes = raw, size
            reply = {"op": "result", "utt": utt.key, "seq": request.get("seq"), "final": final, "text": text}
            reply["language"] = language
        reply["audio_ms"] = size // 32
        reply["decode_ms"] = round(elapsed, 1)
        if turn is not None:
            with suppress(Exception):
                reply["turn_p"] = round(await turn, 4)
        with suppress(Exception):
            await ws.send(json.dumps(reply, ensure_ascii=False))

    async def serve(self, ws):
        utterances = {}
        current = None
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    if current is not None and len(current.pcm) + len(message) <= MAX_SECONDS * 32000:
                        current.pcm.extend(message)
                    if current is not None and current.oneshot:
                        clip, current = current, None

                        async def once(loop, utt=clip):
                            raw, _, elapsed = await loop.run_in_executor(self.gpu, self._decode, utt, True, True)
                            language, text = split_hypothesis(raw)
                            reply = {"op": "transcribed", "id": utt.key, "text": text, "language": language}
                            reply["decode_ms"] = round(elapsed, 1)
                            with suppress(Exception):
                                await ws.send(json.dumps(reply, ensure_ascii=False))

                        self.submit(2, once)
                    continue
                request = json.loads(message)
                op = request.get("op")
                if op == "open":
                    current = utterances[request["utt"]] = Utterance(request["utt"], request.get("context") or "")
                    if len(utterances) > 16:  # the gateway forgot to close old utterances
                        utterances.pop(next(iter(utterances)))
                elif op in ("decode", "verify"):
                    utt = utterances.get(request.get("utt"))
                    if utt is None:
                        continue
                    if op == "decode" and not request.get("final"):
                        # Only the newest partial matters. Replace one that has not started yet.
                        waiting = utt.queued is not None
                        utt.queued = request
                        if waiting:
                            continue

                        async def partial(loop, utt=utt):
                            newest, utt.queued = utt.queued, None
                            if newest is not None:
                                await self.decode(ws, utt, newest, loop)

                        self.submit(1, partial)
                    else:
                        utt.queued = None  # a final supersedes partials of the same utterance

                        async def full(loop, utt=utt, request=request):
                            await self.decode(ws, utt, request, loop)

                        self.submit(0 if op == "decode" else 2, full)
                elif op == "close":
                    gone = utterances.pop(request.get("utt"), None)
                    if gone is current:
                        current = None
                elif op == "transcribe":
                    # The next binary frame is one complete clip (for example recent screen audio).
                    current = Utterance(request.get("id", ""), request.get("context") or "")
                    current.oneshot = True
                elif op == "ping":
                    await ws.send(json.dumps({"op": "pong", "stats": self.stats}))
        except Exception:
            pass  # a dropped gateway connection ends its utterances


async def main(port):
    from websockets.asyncio.server import serve

    key = speech_key()
    started = time.time()
    recognizer = Recognizer()
    turn_model = TurnModel() if TURN_MODEL.is_file() else None
    service = Service(recognizer, turn_model)
    print(f"asr ready in {time.time() - started:.1f}s turn_model={bool(turn_model)}", flush=True)

    async def handler(ws):
        if ws.request.headers.get("Authorization") != "Bearer " + key:
            await ws.close(code=1008)
            return
        await service.serve(ws)

    worker = asyncio.create_task(service.run())
    async with serve(handler, "127.0.0.1", port, max_size=8 << 20, compression=None, ping_interval=None):
        print(f"asr listening on 127.0.0.1:{port}", flush=True)
        await worker


def clean_partial(text):
    """Partials often end with speculative sentence punctuation. Hide it until it is confirmed."""
    return re.sub(r"[。.!！?？，,]+$", "", text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    asyncio.run(main(parser.parse_args().port))
