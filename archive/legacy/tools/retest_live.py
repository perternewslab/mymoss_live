"""Paired synthetic traces. Use --allow-cloud explicitly for the metered provider."""

import argparse
import asyncio
import hashlib
import json
import random
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from server import local_live, moss, speech
from server.config import ROOT as FAMILY
from tools import bench_live as b
from tools import voice_challenges as challenge

ROOT = b.ROOT / "retest"
ACK = b.Case("ack", "怎样比较两个分数的大小？", "可以先通分。", ("我不太懂，能不能给我一点提示？", "嗯嗯。"))
CASES = (*challenge.CASES, b.HOLDOUT[0], b.HOLDOUT[2], ACK)
ROUNDS = 3


def order():
    for index in range(1, ROUNDS + 1):
        cases = list(CASES)
        random.Random(20261213 + index).shuffle(cases)
        for case in cases:
            yield index, case


def audible_blocks(pcm):
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    for offset in range(0, len(x), 480):
        y = x[offset : offset + 480]
        if np.dot(y, y) >= len(y) * 180**2:
            yield offset / 48000, (offset + len(y)) / 48000


class Trace(b.Player):
    """Apply the virtual playhead and stops before scoring audible output."""

    def __init__(self):
        super().__init__()
        self.scheduled = []
        self.blocks = []

    def receive(self, frame, now):
        super().receive(frame, now)
        if isinstance(frame, bytes) and self.context is None and self.clips:
            start, end, info = self.clips[-1]
            if self.scheduled and self.scheduled[-1][0] == start:
                return
            run = info["run_id"]
            self.scheduled.append((start, run, frame))
            self.blocks.extend((run, start + x, start + y) for x, y in audible_blocks(frame))

    def heard(self, now, include_bc=False):
        return [
            (run, x, min(y, self.stops.get(run, now), now))
            for run, x, y in self.blocks
            if (include_bc or run not in self.backchannels) and x < min(self.stops.get(run, now), now)
        ]

    def waveform(self, now, epoch):
        out = np.zeros(round((now - epoch) * 48000), dtype="<i2")
        for start, run, pcm in self.scheduled:
            pos = round((start - epoch) * 48000)
            stop = round((min(now, self.stops.get(run, now)) - epoch) * 48000)
            src = np.frombuffer(pcm, dtype="<i2")
            n = min(len(src), stop - pos)
            if n > 0:
                out[pos : pos + n] = src[:n]
        return out


def stats(player, now, starts, ends, row):
    heard = player.heard(now)
    heads = {}
    for run, x, _ in heard:
        heads.setdefault(run, x)
    row["first_ms"] = [round((x - end) * 1000) for x, end in zip(heads.values(), ends, strict=False)]
    row["runs"] = len(heads)
    row["early"] = any(n < 0 for n in row["first_ms"])
    row["ended"] = bool(heads) and next(reversed(heads)) in player.completed
    row["backchannels"] = len({r for r, _, _ in player.heard(now, True)} & player.backchannels)
    if ends:
        row["final_reply_ms"] = next(
            (round(1000 * (t - ends[-1])) for t in heads.values() if t >= ends[-1]), None
        )
    if len(starts) == 2 and heads:
        run = next(iter(heads))
        onset = starts[1]
        old = [(x, y) for r, x, y in heard if r == run]
        row["overlap"] = any(x <= onset + 0.03 and y >= onset - 0.03 for x, y in old)
        row["audible_after_ms"] = round(sum(max(0, y - max(onset, x)) for x, y in old) * 1000)
        row["last_sound_ms"] = max(0, round((old[-1][1] - onset) * 1000))
        if run in player.stops and player.stops[run] >= onset:
            row["stop_ms"] = round((player.stops[run] - onset) * 1000)


async def play(conn, clips, row):
    player = Trace()
    starts, ends = [], []
    epoch = perf_counter()
    due = epoch + b.PERIOD
    max_late = 0
    data = b""

    async def listen():
        while True:
            frame = await conn.recv()
            player.receive(frame, perf_counter())

    worker = asyncio.create_task(listen())
    try:
        while True:
            await asyncio.sleep(max(0, due - perf_counter()))
            if worker.done():
                worker.result()
            now = perf_counter()
            max_late = max(max_late, now - due)
            due += b.PERIOD
            player.tick(now)
            while player.receipts:
                await conn.send(player.receipts.pop(0))
            heard = player.heard(now)
            if not starts and now - epoch >= 0.22:
                data = clips[0]
                starts.append(now - b.PERIOD)
            elif len(clips) == 2 and len(ends) == 1 and len(starts) == 1 and heard:
                # Aim for genuinely audible overlap rather than a silent chunk.
                elapsed = now - heard[0][1]
                if elapsed >= 0.47 and (heard[-1][2] >= now - 0.035 or elapsed >= 1.0):
                    data = clips[1]
                    starts.append(now - b.PERIOD)
            frame, data = data[: b.FRAME], data[b.FRAME :]
            if frame and not data:
                ends.append(now - (b.FRAME - len(frame)) / 32000)
            await conn.send(frame.ljust(b.FRAME, b"\0"))
            if not ends or data:
                continue
            wait = now - ends[-1]
            if len(ends) == len(clips) and heard:
                last = heard[-1][0]
                played = player.completed.get(last)
                if (
                    played
                    and now > played + 0.45
                    and (any(t >= ends[-1] for r, t in player.onsets.items() if r == last) or wait >= 3)
                ):
                    break
            if (
                wait > 8
                and not player.clips
                and not data
                and (not heard or heard[-1][0] not in player.completed)
            ):
                row["error"] = "response_timeout"
                break
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        now = perf_counter()
        row["max_late_ms"] = round(1000 * max_late)
        stats(player, now, starts, ends, row)
        row["starts_ms"] = [round(1000 * (x - epoch)) for x in starts]
        row["ends_ms"] = [round(1000 * (x - epoch)) for x in ends]
        row["_pcm"] = player.waveform(now, epoch)


@asynccontextmanager
async def gateway(prompt, pace="normal"):
    # Run the same original client against the local WebSocket endpoint.
    key = (FAMILY / "data/live-gateway/token.txt").read_text("ascii").strip()
    async with moss._DirectConnect(
        "ws://127.0.0.1:18770/v1/realtime?model=moss-live-1.1",
        additional_headers={"Authorization": "Bearer " + key},
        proxy=None,
        compression=None,
        logger=moss._WIRE,
    ) as socket:
        conn = moss.MossConnection(socket)
        async with asyncio.timeout(26):
            await conn.attach(prompt)
            if pace != "normal":
                await conn.send({"action": "session.update", "session": {"scenario": {"preset": pace}}})
                updated = await conn._wait("session.updated")
                if updated.get("error"):
                    raise RuntimeError("Cannot set scenario")
        yield conn


async def measure(name, case, index, folder, clips=None, *, pace="normal"):
    open_live = {"moss": moss.open_live, "local": local_live.open_live, "gateway": gateway}[name]
    if clips is None:
        clips = challenge.clips(case)
    digest = hashlib.sha256(case.prompt.encode())
    for clip in clips:
        digest.update(hashlib.sha256(clip).digest())
    row = dict(case=case.name, round=index, sha256=digest.hexdigest(), turns=[], attempts=[])
    before = perf_counter()
    for attempt in range(6):
        started = perf_counter()
        try:
            async with open_live(case.prompt, **({"pace": pace} if name == "gateway" else {})) as conn:
                row["connect_ms"] = round(1000 * (perf_counter() - started))
                row["attempts"].append("ready")
                try:
                    async with asyncio.timeout(26):
                        await play(conn, clips, row)
                finally:
                    await conn.finish()
                    row["turns"] = conn.turns
                    row["metered_ms"] = conn.usage.get("audio_duration_ms")
        except Exception as exc:
            code = exc.code if isinstance(exc, moss.MossError) else type(exc).__name__
            if "connect_ms" not in row:
                row["attempts"].append(code)
                if (
                    code in ("concurrency_limit_exceeded", "rate_limit_exceeded", "timeout", "unavailable")
                    and attempt < 5
                ):
                    print(name, index, case.name, code, flush=True)
                    await asyncio.sleep(min(10, 2 + 2 * attempt))
                    continue
            row["error"] = code
        break
    row["elapsed_ms"] = round(1000 * (perf_counter() - before))
    if "_pcm" in row:
        pcm = row.pop("_pcm")
        (folder / f"{index}-{case.name}.wav").write_bytes(speech.wav(pcm.tobytes(), 48000))
    return row


async def run(name, folder):
    folder.mkdir(exist_ok=True, parents=True)
    spent = 0
    for index, case in order():
        path = folder / f"{index}-{case.name}.json"
        if path.exists():
            row = json.loads(path.read_text("utf-8"))
        else:
            row = await measure(name, case, index, folder)
            path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                index, case.name, row.get("first_ms"), row.get("stop_ms"), row.get("error", "ok"), flush=True
            )
        spent += row.get("metered_ms") or (row["elapsed_ms"] if "connect_ms" in row else 0)
        if name == "moss" and (
            spent > 510000
            or row.get("error")
            in {"authentication_error", "billing_error", "permission_error", "insufficient_credits"}
        ):
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=("moss", "local", "gateway", "prepare"))
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.provider == "moss" and not args.allow_cloud:
        parser.error("Requires --allow-cloud. MOSS may charge for calls.")
    if args.provider == "prepare":
        b.prepare((ACK, b.HOLDOUT[0], b.HOLDOUT[2]))
    else:
        asyncio.run(run(args.provider, args.folder / args.provider))
