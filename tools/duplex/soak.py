"""One long call: does anything drift?

    python -m tools.duplex.soak local --minutes 30 --out data/duplex/soak/local-30.json

Keeps a single session open and talks to it for the whole period: short
questions in Chinese and English, small talk and reasoning questions. Every
fifth turn a long answer is interrupted, every seventh a listener's "嗯" is
spoken over a long answer. The first and the last third of the call are
reported side by side, so that a leak, a growing prompt or a drifting audio
clock shows up as a difference between the two. The caller's name and favourite
sport are mentioned once at the start and asked for at the very end.

`moss` sends the fixed synthetic test speech to the metered cloud service for
the whole period and is refused without --allow-cloud.
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from tools.duplex import corpus, scenarios
from tools.duplex.client import LiveClient
from tools.duplex.run import MODEL, target

QUESTIONS = [*scenarios._LATENCY, *((voice, text) for voice, text, _ in scenarios._REASON), scenarios._TOOL_SAY[2]]
CUTS = [item[:2] for item in scenarios._INTERRUPTS]
NODS = list(scenarios._BACKCHANNELS)
FACT = ("zh-m", "对了，先告诉你一下，我叫小林，我最喜欢的运动是爬山。")
RECALL = ("zh-m", "你还记得我叫什么名字，最喜欢什么运动吗？")


def opener(voice):
    return scenarios.LONG_EN if voice.startswith("en") else scenarios.LONG_ZH


def forget(client):
    """Drop what the test client remembers of finished turns. Its bookkeeping must not be what slows down."""
    trace = client.trace
    for store in (trace.events, trace.chunks, trace.utterances, trace.kinds, trace.completed):
        store.clear()


async def turn(c, index):
    if index % 5 == 0:
        item = CUTS[(index // 5) % len(CUTS)]
        got = await scenarios._overlap(c, opener(item[0]), scenarios.clip(item), label="interrupt")
        return {
            "kind": "interrupt",
            "first_audio_ms": got.get("first_audio_ms"),
            "stopped": bool(got.get("stopped")),
            "stop_ms": got.get("last_sound_after_onset_ms"),
            "new_reply_ms": got.get("new_reply_ms_after_overlay_end"),
        }
    if index % 7 == 0:
        item = NODS[(index // 7) % len(NODS)]
        got = await scenarios._overlap(c, opener(item[0]), scenarios.clip(item), label="backchannel")
        return {
            "kind": "backchannel",
            "first_audio_ms": got.get("first_audio_ms"),
            "kept_talking": bool(got.get("continued_after_overlay")),
        }
    item = QUESTIONS[index % len(QUESTIONS)]
    utt, run, row = await scenarios._ask(c, scenarios.clip(item), f"t{index}")
    decision = c.trace.find("input.completed", after=utt.start)
    row = await scenarios._finish(c, run, row)
    label = (decision[1].get("decision") or {}).get("label") if decision else None
    return {"kind": "ask", "first_audio_ms": row["first_audio_ms"], "label": label, "reply": (row.get("reply") or "")[:40]}


async def call(provider, minutes):
    base, headers = target(provider)
    await corpus.prepare(sorted({*QUESTIONS, *CUTS, *NODS, scenarios.LONG_ZH, scenarios.LONG_EN, FACT, RECALL}))
    rows = []
    async with LiveClient(f"{base}?model={MODEL}", headers=headers, name=f"{provider}:soak") as c:
        await c.attach()
        await c.update(persona=scenarios.PERSONA, instructions=scenarios.INSTRUCTIONS, scenario={"preset": "normal"})
        await c.media(playback="client")
        await c.microphone(True)
        await c.sleep(0.5)
        started, index = time.perf_counter(), 0
        _, run, row = await scenarios._ask(c, scenarios.clip(FACT), "fact")
        await scenarios._finish(c, run, row)
        forget(c)
        while time.perf_counter() - started < minutes * 60 and not c.error:
            index += 1
            c.max_late = 0.0
            minute = round((time.perf_counter() - started) / 60, 2)
            try:
                row = await asyncio.wait_for(turn(c, index), 240)
            except Exception as exc:  # keep going: one bad turn is a finding, not the end of the test
                row = {"kind": "failed", "error": f"{type(exc).__name__}: {exc}"[:200]}
            await c.wait_quiet(0.8, 180)
            row.update(minute=minute, send_late_ms=round(c.max_late * 1000))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            forget(c)
            await c.sleep(0.6)
        _, run, row = await scenarios._ask(c, scenarios.clip(RECALL), "recall")
        memory = (await scenarios._finish(c, run, row)).get("reply") or ""
        await c.close()
        return {
            "provider": provider,
            "memory": {"reply": memory, "name": "小林" in memory, "sport": "爬山" in memory or "登山" in memory},
            "minutes": round((time.perf_counter() - started) / 60, 1),
            "rtt_ms": c.median_rtt(),
            "server_error": c.error,
            "usage": c.trace.usage,
            "turns": rows,
        }


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values)) if values else None


def summarize(result):
    rows = result["turns"]
    asks = [r for r in rows if r["kind"] == "ask"]
    cuts = [r for r in rows if r["kind"] == "interrupt"]
    nods = [r for r in rows if r["kind"] == "backchannel"]
    third = max(1, len(asks) // 3)
    half = max(1, len(cuts) // 2)

    def thirds(items):
        return {"first_third_p50": median(r["first_audio_ms"] for r in items[: max(1, len(items) // 3)]),
                "last_third_p50": median(r["first_audio_ms"] for r in items[-max(1, len(items) // 3):])}  # fmt: skip

    out = {
        "minutes": result["minutes"],
        "turns": len(rows),
        "failed_turns": sum(r["kind"] == "failed" for r in rows),
        "questions": len(asks),
        "answered": sum(r["first_audio_ms"] is not None for r in asks),
        "first_audio_p50_first_third": median(r["first_audio_ms"] for r in asks[:third]),
        "first_audio_p50_last_third": median(r["first_audio_ms"] for r in asks[-third:]),
        "by_route": {label: thirds([r for r in asks if r.get("label") == label]) for label in ("Q", "T") if any(r.get("label") == label for r in asks)},
        "interruptions": len(cuts),
        "stopped": sum(r["stopped"] for r in cuts),
        "stop_p50_first_half": median(r["stop_ms"] for r in cuts[:half]),
        "stop_p50_last_half": median(r["stop_ms"] for r in cuts[-half:]),
        "backchannels": len(nods),
        "kept_talking": sum(r["kept_talking"] for r in nods),
        "max_send_late_ms": max((r["send_late_ms"] for r in rows), default=0),
        "remembered_name_and_sport": result["memory"]["name"] and result["memory"]["sport"],
        "server_error": result["server_error"],
        "usage": result["usage"],
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("provider", choices=("local", "moss"))
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--out", default="")
    options = parser.parse_args()
    if options.provider == "moss" and not options.allow_cloud:
        parser.error("moss sends audio to a metered cloud service. Pass --allow-cloud to proceed.")
    outcome = asyncio.run(call(options.provider, options.minutes))
    outcome["summary"] = summarize(outcome)
    print(json.dumps(outcome["summary"], ensure_ascii=False, indent=1))
    if options.out:
        Path(options.out).parent.mkdir(parents=True, exist_ok=True)
        Path(options.out).write_text(json.dumps(outcome, ensure_ascii=False, indent=1), "utf-8")
