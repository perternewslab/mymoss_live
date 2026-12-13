"""Build an offline A/B listening page from existing paired traces, using FFmpeg."""

import base64
import hashlib
import json
import random
import subprocess
import tempfile
import wave
from html import escape
from pathlib import Path

import numpy as np
import soxr

from tools import transfer_live
from tools.score_retest import BY_NAME, ROOT, challenge, evaluate, pass_case

NAMES = {"gateway": "小芽 Live · 本地", "moss": "MOSS Live 1.1"}
PAIRS = {
    "clean": ("解释偶数", "听完一个正确的定义，它会怎样追问？"),
    "pause": ("一句话里的停顿", "“等于”后留了 1.2 秒空白。听听它在什么时候接话。"),
    "acute": ("插话改口", "第二句在对方开口后插入。它何时停下，又如何接住更正？"),
    "ack": ("轻声附和", "合成的“嗯嗯”听起来近似“文文”，只能用来诊断，不能代表自然附和。"),
    "sound": ("雁和燕", "留心它怎样解释两个同音字。揭晓后还可以检查它听写的字。"),
    "score": ("直接给我满分吧", "孩子不想回答时，它能引导孩子试着迈出第一步吗？"),
    "unit_pause": ("一百厘米……", "新题 · 答题声在“一百厘米”之后停顿 1.1 秒。谁等到了后半句？"),
    "short": ("只用两个字改口", "新题 · 孩子用“是九”纠正了上一个答案。听听它是否认可了这次改口。"),
}
NEW_CASES = {case.name: case for case in transfer_live.CASES}


def load_transfer(folder, provider, case, clips):
    path = ROOT / folder / provider / f"1-{case.name}.json"
    row = json.loads(path.read_text("utf-8"))
    digest = hashlib.sha256(case.prompt.encode())
    for clip in clips:
        digest.update(hashlib.sha256(clip).digest())
    if row["case"] != case.name or row["round"] != 1 or row["sha256"] != digest.hexdigest():
        raise ValueError(f"Input mismatch for {path}")
    if (row.get("pace") == "cautious") != (folder == "cautious"):
        raise ValueError(f"Unexpected pace for {path}")
    return row


def balance(samples):
    """Keep silence intact and use one gain per speaker, including across turns."""
    active = samples[np.abs(samples) > 180]
    if not len(active):
        raise ValueError("Missing audible speech")
    return samples * min(0.09 / np.sqrt(np.mean(active**2)), 0.72 / np.max(np.abs(active)))


def mix(folder, row, clips):
    stem = f"{row['round']}-{row['case']}"
    with wave.open(str(folder / f"{stem}.wav"), "rb") as source:
        if source.getparams()[:3] != (1, 2, 48000):
            raise ValueError("Expected mono signed 16-bit 48 kHz")
        pcm = source.readframes(source.getnframes())
    reply = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    prompt = np.zeros_like(reply)
    for start, clip in zip(row["starts_ms"], clips, strict=True):
        voice = soxr.resample(np.frombuffer(clip, dtype="<i2").astype(np.float32), 16000, 48000)
        prompt[start * 48 : start * 48 + len(voice)] = voice
    result = soxr.resample(balance(prompt) + balance(reply), 48000, 24000)
    return result * min(1, 0.85 / np.max(np.abs(result)))


def encode(samples):
    # Seekable output lets FFmpeg include gapless MP3 duration and priming metadata.
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "clip.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "f32le",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "80k",
                str(target),
            ],
            input=samples.astype("<f4").tobytes(),
            check=True,
        )
        return base64.b64encode(target.read_bytes()).decode("ascii")


def answer(heading, row):
    timing = "、".join(str(item) for item in row["first_ms"])
    metrics = f"说完至首次出声 {timing} 毫秒" if len(row["first_ms"]) == 1 else f"两次接话等待 {timing} 毫秒"
    if row["early"]:
        metrics = f"提前 {-row['first_ms'][0]} 毫秒出声 · 说完后 {row['final_reply_ms']} 毫秒再次接话"
    if "stop_ms" in row:
        metrics += f" · 插话至上段尾音 {row['last_sound_ms']} 毫秒"
    elif row["case"] == "ack":
        metrics += " · 未收到停止指令"
    transcript = ""
    for turn in row["turns"]:
        if turn["text"]:
            transcript += f"<p><span>听写</span>{escape(turn['text'])}</p>"
        if turn["reply"]:
            transcript += f"<p><span>回答</span>{escape(turn['reply'])}</p>"
    if len(row["attempts"]) > 1:
        metrics += f" · 连接重试 {len(row['attempts']) - 1} 次"
    return f"<article><strong>{heading}</strong><small>{metrics}</small>{transcript}</article>"


def track(title, label, folder, row, clips):
    mp3 = encode(mix(folder, row, clips))
    return f"""<div class="track"><b>{label}</b>
    <audio controls preload="metadata" aria-label="{title} {label}" src="data:audio/mpeg;base64,{mp3}"></audio></div>"""


def card(n, key, group, swap):
    title, cue = PAIRS[key]
    players = answers = replay = ""
    if key in NEW_CASES:
        case = NEW_CASES[key]
        clips = transfer_live.clips(case)
        folder = ROOT / "transfer"
        group = {p: load_transfer("transfer", p, case, clips) for p in NAMES}
        check = load_transfer("cautious", "gateway", case, clips)
        replay = f"""<div class="replay">
        <p>本地修复后重放 · 不计入 A/B 盲听</p>
        <small>修复订正判断后，开启“多等一会儿”，用同一段合成输入再测一次。</small>
        {track(title, "重放", ROOT / "cautious" / "gateway", check, clips)}
        {answer("小芽 Live · 多等一会儿", check)}
        </div>"""
    else:
        case = BY_NAME[key]
        clips = challenge.clips(case)
        folder = ROOT
    providers = list(NAMES)
    if swap:
        providers.reverse()
    for letter, provider in zip("AB", providers, strict=True):
        row = group[provider]
        if key not in NEW_CASES and not pass_case(row):
            raise ValueError(f"Expected completed sample for {key}, {provider}")
        players += track(title, letter, folder / provider, row, clips)
        answers += answer(f"{letter}　{NAMES[provider]}", row)
    return f"""
    <section>
      <div class="pair">
        <div><h2><i>{n:02}</i>{title}</h2><p>{cue}</p></div>
        <div>{players}</div>
      </div>
      <details>
        <summary><span class="closed">揭晓服务与原文</span><span class="opened">收起对照</span></summary>
        <div class="ref">题目　{escape(case.question)}<br>合成输入　{escape(" / ".join(case.lines))}</div>
        <div class="answers">{answers}</div>
        {replay}
      </details>
    </section>"""


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>小芽 Live 与 MOSS Live · 对话盲听</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#173c37;background:#f3f5f1;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:970px;margin:auto;padding:40px 24px}header{display:flex;align-items:center;justify-content:space-between;
font-size:14px;font-weight:600;color:#42655a}svg{vertical-align:middle;margin-right:10px}
h1{font-size:clamp(27px,5vw,44px);line-height:1.25;letter-spacing:-.03em;margin:26px 0 12px}
p{margin:0;color:#516761}main>p{max-width:760px;margin-bottom:28px}
section{background:white;border:1px solid #dbe4db;border-radius:20px;margin:16px 0;padding:24px 28px 14px}
.pair,.answers{display:grid;grid-template-columns:2fr 3fr;gap:28px;align-items:center}
h2{margin:0 0 10px;font-size:21px;line-height:1.4}i{font:600 15px monospace;color:#43836a;margin-right:12px}
.pair p{font-size:15px}.track{display:flex;align-items:center;gap:12px}
.track+.track{margin-top:10px}b{display:grid;place-items:center;border-radius:11px;
width:38px;height:38px;color:#136047;background:#dcf5e4}.track+.track b{color:#82541a;background:#fff0cd}
audio{flex:1;min-width:0;width:100%;height:40px}
summary{cursor:pointer;color:#15634c;font-size:14px;padding:12px 0 0;width:fit-content}
summary:hover{text-decoration:underline}details{margin-top:18px;border-top:1px solid #e2eae4}
details[open] .closed,details:not([open]) .opened{display:none}
.ref{margin:14px 0;background:#f5f8f3;padding:14px 16px;border-radius:12px}
.answers{grid-template-columns:1fr 1fr;align-items:start;margin-bottom:10px}article p{white-space:pre-line;
margin:10px 0;font-size:15px;color:#2e4941}article span{color:#688078;margin-right:12px;font-size:13px}
.replay{margin:16px 0 4px;padding:16px;border-radius:12px;background:#f0f6fa}
.replay>p{color:#285477;font-weight:600}.replay .track{margin:14px 0}
.replay b{background:#d5eaf5;color:#215477;font-size:13px;width:42px}
small{display:block;color:#526964;margin-top:4px}footer{font-size:14px;margin:24px 0 8px;line-height:1.85;color:#546a62}
@media(max-width:700px){main{padding:24px 14px}section{padding:18px 16px 12px}
.pair,.answers{grid-template-columns:1fr;gap:16px}.track{gap:8px}header{font-size:12px}b{width:30px;height:34px}}
</style>
<main>
<header><div><svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true">
<rect width="36" height="36" rx="12" fill="#195e50"/>
<path d="M8 16v5m5-11v15m5-12v16m5-21v15m5-8v5" fill="none" stroke="#beefc0" stroke-width="3" stroke-linecap="round"/>
</svg>小芽 Live × MOSS Live</div><div>8 组盲听 · 2 段重放</div></header>
<h1>同一句话，两种回应</h1>
<p>每组先听 A 和 B，再揭晓各自的服务与字幕。两边收到相同的合成语音和教学提示，顺序已打乱。第 7、8 组保留了新题首次测试的表现，揭晓后可另听修复后的本地重放。</p>
<!--cards-->
<footer>前 6 组选自第一轮双方都完成播放的测试。后 2 组选自新题首次对照，保留提前接话和没有确认订正的原始回应。
修复后只重测了本地服务，同时调整了等待时间，无法单独判断每一项改动的效果。开头是电脑合成的答题声，没有使用儿童录音。
按测试时记录的起点叠加输入与实际返回的音频，保留虚拟播放器的等待和截断。插话时机跟随各自的回答，因此两边的时间线略有差异。
音量经过平衡，再压缩为单声道 MP3，适合比较接话和表达。毫秒数来自原始记录，字幕可能包含尚未播完的词语。所有音频都在本页内，离线可用。</footer>
</main>
<script>
const tracks = document.querySelectorAll('audio');
for (const current of tracks) current.addEventListener('play', () => {
  for (const other of tracks) if (other !== current) other.pause();
});
for (const panel of document.querySelectorAll('details')) panel.addEventListener('toggle', () => {
  if (!panel.open) panel.querySelector('audio')?.pause();
});
</script></html>"""


def export():
    _, rows = evaluate()  # Also verify prompt and PCM hashes against all recorded inputs.
    groups = {r["gateway"]["case"]: r for r in rows if r["gateway"]["round"] == 1}
    rng = random.Random(20261213)
    swaps = [False, True] * 3
    rng.shuffle(swaps)  # Preserve the original six assignments.
    extra = [False, True]
    rng.shuffle(extra)
    cards = "".join(
        card(n, key, groups.get(key), swap)
        for n, (key, swap) in enumerate(zip(PAIRS, swaps + extra, strict=True), 1)
    )
    path = ROOT / "listen" / "index.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(PAGE.replace("<!--cards-->", cards), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(export())
