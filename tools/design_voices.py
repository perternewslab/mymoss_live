"""Create the built-in voice references with VoxCPM2 voice design.

Run on the GPU host in the synthesis environment while the recognition worker
is up:

    /opt/live/venv-tts/bin/python -m tools.design_voices [--only xiaoya,leo] [--candidates 5]

For every voice several candidates are generated from a text description. Each
is screened without listening: recognition round trip (wrong words disqualify),
median pitch against the intended range, speaking rate, level and clipping. The
best candidate is then used as a cloning reference for two unseen sentences and
must pass the same checks before it is written to ``server/voices``.
"""

import argparse
import asyncio
import json
import unicodedata
import wave

import numpy as np

from server.config import MODELS, VOICES, speech_key

SPECS = [
    dict(
        id="xiaoya", name="小芽", language="zh", gender="female", pitch=(170, 290),
        description="年轻女声，温暖亲切，自然清晰",
        design="年轻女性，二十多岁，声音温暖亲切，自然放松，吐字清晰，语速适中，像朋友聊天",
        text="你好呀，我是小芽，很高兴认识你。今天想聊点什么呢？不管是学习上的问题，还是生活里的小事，我都愿意听你说。",
    ),
    dict(
        id="nuannuan", name="暖暖", language="zh", gender="female", pitch=(150, 260),
        description="温柔知性的成熟女声",
        design="成熟女性，三十岁左右，声音温柔知性，沉稳柔和，语速略慢，娓娓道来",
        text="晚上好，欢迎回来。忙了一整天，先坐下来歇一会儿吧。有什么想说的，慢慢讲，我一直都在这里陪着你。",
    ),
    dict(
        id="mumu", name="沐沐", language="zh", gender="male", pitch=(95, 180),
        description="阳光清爽的年轻男声",
        design="男声，年轻男性，二十五岁左右，嗓音清爽干净，略带磁性，中等偏低的音高，吐字清晰，语速适中",
        text="你好，很高兴能帮到你。有什么问题尽管问我，我们一步一步来，把事情弄明白就好，不用着急。",
    ),
    dict(
        id="laochen", name="老陈", language="zh", gender="male", pitch=(75, 160),
        description="低沉稳重的中年男声",
        design="中年男性，四十多岁，声音低沉浑厚，沉稳可靠，语速从容不迫，像经验丰富的长者",
        text="你好，我是老陈。遇到事情不用着急，咱们先把来龙去脉理清楚，再想办法，总能找到合适的解决之道。",
    ),
    dict(
        id="tongtong", name="童童", language="zh", gender="female", pitch=(230, 420),
        description="活泼可爱的童声",
        design="小女孩，七八岁，童声，声音清脆可爱，活泼天真，充满好奇心，语速轻快",
        text="你好，我是童童。我们一起来玩好不好？你可以给我讲故事，也可以问我问题，我知道很多有趣的事情。",
    ),
    dict(
        id="luna", name="Luna", language="en", gender="female", pitch=(165, 290),
        description="Warm, clear young American woman",
        design="A young American woman in her twenties with a warm, friendly and clear voice, relaxed natural conversational pace",
        text="Hi there, I'm Luna, and it's really nice to meet you. What would you like to talk about today? "
        "Whether it's a quick question or a long story, I'm happy to listen and help.",
    ),
    dict(
        id="leo", name="Leo", language="en", gender="male", pitch=(80, 175),
        description="Calm, confident American man",
        design="Male voice. An American man in his thirties with a calm, confident, deep baritone voice, clear articulation, steady unhurried pace",
        text="Hello, I'm Leo. Thanks for calling. Tell me what's on your mind, and we'll work through it together, "
        "one step at a time, until everything makes sense.",
    ),
    dict(
        id="sonia", name="Sonia", language="en", gender="female", pitch=(160, 270),
        description="Crisp, elegant British woman",
        design="A British woman in her thirties with a crisp, elegant and articulate voice, received pronunciation, composed and pleasant",
        text="Good afternoon, I'm Sonia. It's lovely to hear from you. Do take your time, and let me know "
        "how I can be of help with whatever you have in mind today.",
    ),
]
CHECKS = {
    "zh": ["明天上午九点半，我们在三号会议室见面，记得带上那份二十页的报告。", "其实这个问题没有那么复杂，换个角度想一想，答案就出来了。"],
    "en": ["The meeting starts at half past nine tomorrow in room three, so please bring the twenty page report.", "Honestly, it's simpler than it looks. Try a different angle and the answer appears."],
}  # fmt: skip


def squash(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def error_rate(reference, heard):
    a, b = squash(reference), squash(heard)
    return distance(a, b) / max(1, len(a))


class Listener:
    """One-shot transcription through the running recognition worker."""

    def __init__(self):
        self.ws = None

    async def __aenter__(self):
        from websockets.asyncio.client import connect

        self.ws = await connect(
            "ws://127.0.0.1:18781", additional_headers={"Authorization": "Bearer " + speech_key()}, max_size=8 << 20
        )
        return self

    async def __aexit__(self, *exc):
        await self.ws.close()

    async def hear(self, pcm16k):
        await self.ws.send(json.dumps({"op": "transcribe", "id": "check"}))
        await self.ws.send(pcm16k)
        while True:
            reply = json.loads(await self.ws.recv())
            if reply.get("op") == "transcribed":
                return reply["text"]


def measure(audio, rate, text, language):
    import librosa

    mono16 = librosa.resample(audio, orig_sr=rate, target_sr=16000) if rate != 16000 else audio
    f0, voiced, _ = librosa.pyin(mono16, fmin=60, fmax=500, sr=16000, frame_length=1024)
    pitch = float(np.nanmedian(f0[voiced])) if voiced.any() else 0.0
    seconds = len(audio) / rate
    units = len(squash(text)) if language == "zh" else len(text.split())
    frames = mono16[: len(mono16) // 160 * 160].reshape(-1, 160)
    level = np.sqrt((frames**2).mean(axis=1))
    speech = level[level > max(level.max() * 0.1, 1e-4)]
    return dict(
        seconds=round(seconds, 2),
        rate=round(units / seconds, 2),
        pitch=round(pitch, 1),
        rms=round(float(np.sqrt((speech**2).mean())), 4) if len(speech) else 0.0,
        peak=round(float(np.abs(audio).max()), 3),
        silence=round(float((level < 1e-3).mean()), 2),
        pcm16=(np.clip(mono16, -1, 1) * 32767).astype("<i2").tobytes(),
    )


def acceptable(spec, row):
    low, high = spec["pitch"]
    pace = (3.2, 6.5) if spec["language"] == "zh" else (1.9, 4.3)
    return row["error"] <= 0.04 and low <= row["pitch"] <= high and pace[0] <= row["rate"] <= pace[1] and row["peak"] < 0.99


async def main(only, candidates):
    import torch
    from voxcpm import VoxCPM

    tts = VoxCPM(voxcpm_model_path=str(MODELS / "VoxCPM2"), enable_denoiser=False, optimize=True)
    rate = tts.tts_model.sample_rate
    VOICES.mkdir(parents=True, exist_ok=True)
    index = VOICES / "catalog.json"
    known = {row["id"]: row for row in json.loads(index.read_text("utf-8"))} if index.is_file() else {}
    async with Listener() as listener:
        for spec in SPECS:
            if only and spec["id"] not in only:
                continue
            best = None
            for seed in range(candidates):
                torch.manual_seed(1000 + seed)
                audio = tts.generate(text=f"({spec['design']}){spec['text']}", cfg_value=2.0, inference_timesteps=10)
                row = measure(audio, rate, spec["text"], spec["language"])
                heard = await listener.hear(row["pcm16"])
                row["error"] = round(error_rate(spec["text"], heard), 3)
                if row["error"]:
                    print(spec["id"], "heard", heard, flush=True)
                row["seed"] = seed
                low, high = spec["pitch"]
                centre = abs(row["pitch"] - (low + high) / 2) / (high - low)
                row["score"] = row["error"] * 20 + centre + (0 if acceptable(spec, row) else 5)
                brief = {k: row[k] for k in ("seed", "seconds", "rate", "pitch", "rms", "peak", "error", "score")}
                print(spec["id"], "candidate", json.dumps(brief), flush=True)
                if best is None or row["score"] < best["score"]:
                    best = row
            if not acceptable(spec, best):
                print(spec["id"], "REJECTED: no candidate passed the checks", flush=True)
                continue
            path = VOICES / (spec["id"] + ".wav")
            with wave.open(str(path), "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", ""))
                handle.writeframes(best["pcm16"])
            # The reference must also clone well onto unseen text.
            cache = tts.tts_model.build_prompt_cache(reference_wav_path=str(path))
            verdicts = []
            for text in CHECKS[spec["language"]]:
                torch.manual_seed(7)
                audio, _, _ = tts.tts_model.generate_with_prompt_cache(target_text=text, prompt_cache=cache)
                row = measure(audio.squeeze(0).float().numpy(), rate, text, spec["language"])
                row["error"] = round(error_rate(text, await listener.hear(row["pcm16"])), 3)
                verdicts.append(row)
                print(spec["id"], "clone", json.dumps({k: row[k] for k in ("seconds", "rate", "pitch", "rms", "error")}), flush=True)
            # Pitch on a single short sentence is noisy. Allow some slack around the design range.
            low, high = spec["pitch"][0] * 0.8, spec["pitch"][1] * 1.25
            ok = all(v["error"] <= 0.06 and low <= v["pitch"] <= high for v in verdicts)
            if not ok:
                path.unlink()
                print(spec["id"], "REJECTED: cloning check failed", flush=True)
                continue
            known[spec["id"]] = {k: spec[k] for k in ("id", "name", "language", "gender", "description")}
            known[spec["id"]]["reference_text"] = spec["text"]
            order = [s["id"] for s in SPECS]
            rows = sorted(known.values(), key=lambda r: order.index(r["id"]) if r["id"] in order else 99)
            index.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", "utf-8")
            print(spec["id"], "saved", path.name, f"seed={best['seed']} pitch={best['pitch']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", type=lambda s: set(s.split(",")), default=None)
    parser.add_argument("--candidates", type=int, default=5)
    options = parser.parse_args()
    asyncio.run(main(options.only, options.candidates))
