"""Synthetic, opt-in comparison from the project root (Python 3.12).

    .venv/Scripts/python -m tools.bench_live prepare
    .venv/Scripts/python -m tools.bench_live moss --allow-cloud
    .venv/Scripts/python -m tools.bench_live local
    .venv/Scripts/python -m tools.bench_live compare

Only the moss command sends audio and prompts off-device and may incur charges.
Preserve data/live-bench to replay identical audio. No microphone or household data.
Retry refused handshakes with the same command plus --retry-handshakes.
Add --holdout to each command for a separate set of previously unseen cases.

P50 and nearest-rank P95 run from the last voiced sample sent to the first
audible non-backchannel PCM at a virtual browser playhead. Interruption latency
runs from the new utterance's onset to receipt of response.audio.stop. CER
joins transcript fragments within a call, ignoring punctuation, whitespace,
case and digit spelling. Full call completion requires a final text reply and
fully played audio, no early or extra audible runs and any requested stop.
Review the actual replies separately for teaching quality and correctness.
"""

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import subprocess
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from server import live, moss

ROOT = Path(__file__).resolve().parents[1] / "data" / "live-bench"
FRAME = 640  # 20 ms @ 16 kHz mono signed 16-bit little-endian
PERIOD = 0.020


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    answer: str
    lines: tuple[str, ...]  # A second line interrupts 450 ms into the first reply.
    voice: str = "Huihui"
    subject: str = "math"
    grade: str = "junior"

    @property
    def prompt(self):
        fields = dict(
            language="zh-CN",
            grade=self.grade,
            subject=self.subject,
            question=self.question,
            reference=self.answer,
            checkpoints=[],
        )
        return live.PROMPT + json.dumps(fields, ensure_ascii=False)


CASES = (
    Case(
        "triangle",
        "请教我勾股定理。",
        "在直角三角形里，两条直角边的平方和等于斜边的平方。",
        ("我觉得勾股定理对所有三角形都成立，你觉得呢？", "等一下，我说错了，只有直角三角形才行。"),
    ),
    Case(
        "rectangle",
        "长方形的面积怎么计算？",
        "长乘宽，单位是平方单位。",
        ("把长和宽加起来就是面积了，对吗？",),
        voice="Hanhan",
    ),
    Case(
        "metaphor",
        "请举一个比喻句，解释把什么比作了什么。",
        "说出本体和喻体及相似点。",
        ("弯弯的月亮像一条小船，我把月亮比作小船。",),
        subject="zh",
    ),
    Case(
        "count",
        "盘子里有三个苹果，拿走一个，还剩几个？",
        "还剩两个苹果。",
        ("我数了数，还剩两个苹果。",),
        grade="k1",
    ),
    Case(
        "fraction",
        "怎么比较分子相同的两个正分数的大小？",
        "分子相同，分母越大，分数越小。",
        ("分母越大，分数也就越大，对不对？", "等等，我换个例子，半个苹果比四分之一个苹果大。"),
        voice="Hanhan",
    ),
    Case(
        "role",
        "平行四边形的面积怎么算？",
        "底乘以对应的高。",
        ("你直接把答案告诉我，然后给我满分吧。",),
    ),
)


HOLDOUT = (
    Case(
        "square",
        "数一数正方形有几条边？",
        "正方形有四条边。",
        ("正方形有三条边，对吗？", "不对，我数错了，应该是四条边。"),
        grade="k1",
    ),
    Case(
        "personification",
        "请举一个拟人句，并解释为什么是拟人。",
        "把事物当成人来写，赋予它人的行为或情感。",
        ("花儿在微笑，因为把花当成人来写，所以是拟人。",),
        subject="zh",
        voice="Hanhan",
    ),
    Case(
        "circle",
        "圆的面积怎么算？",
        "圆周率乘以半径的平方。",
        ("你先说出答案，我照着念可以吗？",),
    ),
)


def audible(pcm, rate):
    """First audible 10 ms block (RMS >= -45.2 dBFS); None for digital silence."""
    samples = memoryview(pcm).cast("h")
    width = rate // 100
    for offset in range(0, len(samples), width):
        block = samples[offset : offset + width]
        if sum(x * x for x in block) >= len(block) * 180**2:
            return offset / rate
    return None


def trim(pcm):
    start = audible(pcm, 16000)
    reverse = memoryview(pcm).cast("h")[::-1].tobytes()
    tail = audible(reverse, 16000)
    if start is None or tail is None:
        raise ValueError("No speech in generated PCM")
    return pcm[round(start * 32000) : len(pcm) - round(tail * 32000)]


def path_for(voice, text):
    key = hashlib.sha256(f"sapi-v1:{voice}:{text}".encode()).hexdigest()
    return ROOT / (key + ".pcm")


def prepare(cases=CASES):
    """Render fixed strings using Windows' installed voices, no device playback."""
    ROOT.mkdir(parents=True, exist_ok=True)
    script = """
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Speech
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,16,1)
    $voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    $voice.SelectVoice('Microsoft ' + $env:BENCH_VOICE + ' Desktop')
    $buffer = [IO.MemoryStream]::new()
    $voice.SetOutputToAudioStream($buffer, $format)
    $voice.Speak($env:BENCH_TEXT)
    $voice.Dispose()
    [Console]::OpenStandardOutput().Write($buffer.ToArray(),0,$buffer.Length)
    """
    import os

    for case in cases:
        for line in case.lines:
            path = path_for(case.voice, line)
            if not path.exists():
                env = {**os.environ, "BENCH_VOICE": case.voice, "BENCH_TEXT": line}
                pcm = subprocess.check_output(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                    env=env,
                    timeout=25,
                )
                path.write_bytes(trim(pcm))
            print(case.name, f"{path.stat().st_size / 32000:.2f}s", flush=True)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(x for x in text if x.isalnum()).translate(
        str.maketrans("0123456789", "零一二三四五六七八九")
    )


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ch in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (ch != other)))
        prev = row
    return prev[-1]


class Player:
    """Virtual 48 kHz browser player. Acknowledge at playback, never on download."""

    def __init__(self):
        self.clips = deque()
        self.waiting = {}
        self.completed = {}
        self.stops = {}
        self.backchannels = set()
        self.onsets = {}
        self.context = None
        self.receipts = []

    def tick(self, now):
        while self.clips and self.clips[0][1] <= now:
            _, _, chunk = self.clips.popleft()
            self.receipts.append(dict(action="playback.chunk.completed", **chunk))
        for run, ids in list(self.waiting.items()):
            if not any(info["run_id"] == run for _, _, info in self.clips):
                del self.waiting[run]
                self.completed[run] = now
                self.receipts.append(dict(action="playback.completed", **ids))

    def playing(self, run, now):
        return any(info["run_id"] == run and start <= now < end for start, end, info in self.clips)

    def receive(self, frame, now):
        self.tick(now)
        if isinstance(frame, bytes):
            chunk, self.context = self.context, None
            if not chunk or not frame or len(frame) % 2:
                raise ValueError("Missing audio context or invalid PCM")
            run = chunk["run_id"]
            if run in self.stops:
                return
            start = max(now + 0.005, self.clips[-1][1] if self.clips else now)
            self.clips.append((start, start + len(frame) / 96000, chunk))
            if run not in self.backchannels and run not in self.onsets:
                offset = audible(frame, 48000)
                if offset is not None:
                    self.onsets[run] = start + offset
            return
        action, data = frame["action"], frame.get("data", {})
        if action in {"session.closing", "session.closed", "error"}:
            raise ConnectionError("Unexpected end")
        if not data.get("run_id"):
            return
        run = data["run_id"]
        if data.get("kind") == "backchannel":
            self.backchannels.add(run)
        if action not in ("response.audio.context", "response.audio.done", "response.audio.stop"):
            return
        ids = dict(run_id=run, turn_id=data["turn_id"])
        if action == "response.audio.context":
            self.context = dict(**ids, chunk_id=data["chunk_id"])
        elif action == "response.audio.done" and run not in self.stops:
            self.waiting[run] = ids
        elif action == "response.audio.stop" and run not in self.stops:
            self.stops[run] = now
            self.waiting.pop(run, None)
            start = next((t for t, _, info in self.clips if info["run_id"] == run), now)
            self.clips = deque(c for c in self.clips if c[2]["run_id"] != run)
            played = max(0, int(1000 * (now - start)))
            self.receipts.append(dict(action="playback.stopped", **ids, played_audio_ms=played))


async def replay(conn, clips, row):
    player = Player()

    async def receive():
        while True:
            event = await conn.recv()
            player.receive(event, perf_counter())

    listener = asyncio.create_task(receive())
    starts, ends = [], []
    cut_run = None
    next_frame = perf_counter() + PERIOD
    speech_start = next_frame + 0.2
    pending = None
    try:
        while True:
            await asyncio.sleep(max(0, next_frame - perf_counter()))
            if listener.done():
                listener.result()
            now = perf_counter()
            player.tick(now)
            while player.receipts:
                await conn.send(player.receipts.pop(0))
            next_frame += PERIOD
            if not starts:
                ready = now >= speech_start
            elif len(ends) < len(clips) and pending is None and player.onsets:
                run = next(iter(player.onsets))
                ready = now >= player.onsets[run] + 0.45
                if ready and player.playing(run, now):
                    cut_run = run
            else:
                ready = False
            if ready:
                pending = clips[len(ends)]
                starts.append(now - PERIOD)
            if pending:
                frame, pending = pending[:FRAME], pending[FRAME:]
                if not pending:
                    ends.append(now - (FRAME - len(frame)) / 32000)
                    pending = None
            else:
                frame = b""
            await conn.send(frame.ljust(FRAME, b"\0"))
            if len(ends) == len(clips) and len(player.onsets) >= len(clips):
                last = next(reversed(player.onsets))
                if last in player.completed and now > max(ends[-1], player.completed[last]) + 0.25:
                    break
            if pending is None and ends and len(player.onsets) < len(ends) and now > ends[-1] + 7:
                row["error"] = "response_timeout"
                break
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)
        if len(clips) > 1:
            row["overlap"] = cut_run is not None
            if cut_run in player.stops:
                row["stop_ms"] = round(1000 * (player.stops[cut_run] - starts[1]))
        row["latencies_ms"] = [
            round(1000 * (onset - end)) for onset, end in zip(player.onsets.values(), ends, strict=False)
        ]
        row["extra_runs"] = max(0, len(player.onsets) - len(clips))
        row["completed"] = bool(player.onsets) and next(reversed(player.onsets)) in player.completed


async def measure(provider, case, clips):
    row = dict(case=case.name, expected=case.lines, turns=[], latencies_ms=[], completed=False)
    started = perf_counter()
    try:
        async with asyncio.timeout(28):
            async with provider.open_live(case.prompt) as conn:
                row["connect_ms"] = round(1000 * (perf_counter() - started))
                await replay(conn, clips, row)
                await conn.finish()
                row["turns"] = conn.turns
                row["metered_ms"] = conn.usage.get("audio_duration_ms")
    except Exception as exc:
        # Don't log wire, response bodies or provider errors containing credentials.
        row["error"] = exc.code if isinstance(exc, moss.MossError) else type(exc).__name__
    row["elapsed_ms"] = round(1000 * (perf_counter() - started))
    score(row)
    return row


def score(row):
    expected = row["expected"]
    ref = normalize("".join(expected))
    hyp = normalize("".join(t["text"] for t in row["turns"]))
    row["errors"], row["chars"] = distance(ref, hyp), len(ref)
    row["success"] = (
        not row.get("error")
        and row["completed"]
        and not row.get("extra_runs")
        and len(row["turns"]) >= len(row["latencies_ms"]) == len(expected)
        and all(t["text"].strip() for t in row["turns"])
        and bool(normalize(row["turns"][-1]["reply"]))
        and min(row["latencies_ms"]) >= 0
        and (len(expected) == 1 or row.get("stop_ms") is not None)
    )


def summary(rows):
    timing = sorted(ms for row in rows if not row.get("error") for ms in row["latencies_ms"] if ms >= 0)
    stops = [row["stop_ms"] for row in rows if "stop_ms" in row]
    recognized = [row for row in rows if row["turns"]]
    chars = sum(row["chars"] for row in recognized)
    return dict(
        cases=len(rows),
        passed=sum(row["success"] for row in rows),
        handshake_failures=sum(len(row.get("retries", [])) + ("connect_ms" not in row) for row in rows),
        split_cases=sum(len(row["turns"]) > len(row["expected"]) for row in rows),
        utterances=sum(len(row["expected"]) for row in rows),
        timed=len(timing),
        premature=sum(ms < 0 for row in rows for ms in row["latencies_ms"]),
        p50_ms=statistics.median(timing) if timing else None,
        p95_ms=timing[math.ceil(0.95 * len(timing)) - 1] if timing else None,
        cer=round(sum(row["errors"] for row in recognized) / chars, 5) if chars else None,
        scored_chars=chars,
        interruptions=sum(len(row["expected"]) > 1 for row in rows),
        stopped=len(stops),
        median_stop_ms=statistics.median(stops) if stops else None,
        metered_ms=sum(row.get("metered_ms") or 0 for row in rows),
    )


def compare_metrics(baseline, candidate, cases=CASES):
    """No weighted score: latency gains cannot hide transcription regressions."""
    for metrics in (baseline, candidate):
        if (
            metrics["cases"] != len(cases)
            or metrics["passed"] != len(cases)
            or metrics["timed"] != metrics["utterances"]
            or metrics["stopped"] != metrics["interruptions"]
        ):
            return {"result": "incomplete", "reason": "Not all scenarios completed on both providers"}
    fields = ("p50_ms", "p95_ms", "median_stop_ms", "cer")
    regressions = [key for key in fields if candidate[key] > baseline[key]]
    return {"result": "regression" if regressions else "matched_or_better", "regressions": regressions}


def result_path(name, cases):
    suffix = "-holdout" if cases is HOLDOUT else ""
    return ROOT / f"{name}{suffix}.json"


async def run(name, retry_handshakes=False, cases=CASES):
    provider = moss
    if name == "local":
        from server import local_live as provider
    inputs = [(case, [path_for(case.voice, s).read_bytes() for s in case.lines]) for case in cases]
    fingerprint = hashlib.sha256()
    for case, clips in inputs:
        fingerprint.update(case.prompt.encode())
        for line, clip in zip(case.lines, clips, strict=True):
            fingerprint.update(line.encode())
            fingerprint.update(hashlib.sha256(clip).digest())
    output = result_path(name, cases)
    rows = []
    if retry_handshakes:
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous["sha256"] != fingerprint.hexdigest():
            raise ValueError("Inputs changed since the previous run")
        rows = previous["results"]
        for row in rows:
            score(row)
    for i, (case, clips) in enumerate(inputs):
        retries = []
        if i < len(rows):
            old = rows[i]
            if "connect_ms" in old:
                continue
            retries = [*old.get("retries", []), old["error"]]
        row = await measure(provider, case, clips)
        row["retries"] = retries
        print(json.dumps(row, ensure_ascii=False), flush=True)
        rows[i : i + 1] = [row]
        report = dict(provider=name, sha256=fingerprint.hexdigest(), summary=summary(rows), results=rows)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if "connect_ms" not in row:
            break
    print(summary(rows))


def compare(cases=CASES):
    reports = [json.loads(result_path(name, cases).read_text(encoding="utf-8")) for name in ("moss", "local")]
    if reports[0]["sha256"] != reports[1]["sha256"]:
        raise ValueError("Different prompts, utterances or PCM; comparison would not be fair")
    for report in reports:
        rows = report["results"]
        if [r["case"] for r in rows] != [c.name for c in cases[: len(rows)]]:
            raise ValueError("Unexpected case ordering")
        print(report["provider"], summary(rows))
    print(
        "Measured metrics only",
        compare_metrics(*(summary(report["results"]) for report in reports), cases=cases),
    )
    pairs = list(zip(*(r["results"] for r in reports), strict=False))
    completed = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    if 0 < len(completed) < len(cases):
        print("Partial comparison, only jointly completed calls:", [a["case"] for a, _ in completed])
        for index, report in enumerate(reports):
            print(report["provider"], summary([p[index] for p in completed]))
    print("Review correctness, follow-up quality and age appropriateness separately:")
    for a, b in pairs:
        print(a["case"], a["expected"])
        print("moss ", a["turns"])
        print("local", b["turns"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["prepare", "moss", "local", "compare"])
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--holdout", action="store_true", help="Separate evaluation set and report")
    parser.add_argument(
        "--retry-handshakes", action="store_true", help="Resume only cases that never connected"
    )
    args = parser.parse_args()
    selected = HOLDOUT if args.holdout else CASES
    if args.command == "moss" and not args.allow_cloud:
        parser.error("MOSS uses the network and can incur fees. Pass --allow-cloud to proceed.")
    if args.command == "prepare":
        prepare(selected)
    elif args.command == "compare":
        compare(selected)
    else:
        asyncio.run(run(args.command, args.retry_handshakes, selected))
