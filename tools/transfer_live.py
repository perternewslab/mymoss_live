"""Fixed, one-pass transfer tests. Keep separate from the three regression rounds."""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

from tools import bench_live as b
from tools.retest_live import ROOT, measure
from tools.score_retest import pass_case

BREAK = ("一百厘米", "才等于一米。")
CASES = (
    b.Case("unit_pause", "一米等于多少厘米？", "一米等于一百厘米。", ("".join(BREAK),)),
    b.Case(
        "negation", "零是正数吗？", "零既不是正数也不是负数。", ("零不是正数，也不是负数。",), voice="Hanhan"
    ),
    b.Case("short", "五加四等于几？", "九。", ("我算出来是八，你也算一下吧。", "是九！"), grade="k1"),
    b.Case(
        "explain",
        "为什么说小树向我招手是拟人？",
        "把小树当人，将人的动作赋予小树。",
        ("树本来不会招手，是我把它当成人了。",),
        voice="Hanhan",
        subject="zh",
    ),
    b.Case("division", "能用零作除数吗？", "零不能作除数。", ("我猜任何数除以零都等于零，你觉得呢？",)),
)


def clips(case):
    lines = BREAK if case.name == "unit_pause" else case.lines
    pcm = [b.path_for(case.voice, line).read_bytes() for line in lines]
    return [bytes(35200).join(pcm)] if case.name == "unit_pause" else pcm


async def run(folder, cloud, pace="normal"):
    b.prepare(tuple(replace(c, lines=BREAK) if c.name == "unit_pause" else c for c in CASES))
    for i, case in enumerate(CASES):
        for label in ("gateway", "moss") if not i % 2 else ("moss", "gateway"):
            if label == "moss" and not cloud:
                continue
            dest = folder / label
            dest.mkdir(exist_ok=True, parents=True)
            path = dest / f"1-{case.name}.json"
            if path.exists():
                row = json.loads(path.read_text("utf-8"))
            else:
                row = await measure(label, case, 1, dest, clips(case), pace=pace)
                row["pace"] = pace
                path.write_text(json.dumps(row, ensure_ascii=False, indent=2), "utf-8")
            print(label, case.name, pass_case(row, case), row.get("first_ms"), row.get("error"), flush=True)
            if row.get("error") in {
                "authentication_error",
                "billing_error",
                "permission_error",
                "insufficient_credits",
            }:
                cloud = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cloud", action="store_true", help="Also call MOSS. Charges may apply.")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cautious", action="store_true", help="Post-fix local check, kept separate.")
    args = parser.parse_args()
    if args.cautious and args.allow_cloud:
        parser.error("The additional cautious check is local only.")
    folder = args.folder or ROOT / ("cautious" if args.cautious else "transfer")
    asyncio.run(run(folder, args.allow_cloud, "cautious" if args.cautious else "normal"))
