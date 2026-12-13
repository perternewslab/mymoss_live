"""Blind comparison of what two systems said in reply to the same spoken input.

    python -m tools.duplex.judge data/duplex/runs/local-final data/duplex/runs/moss-base --out data/duplex/judge.json

For every user turn that both systems answered, the two reply texts are shown
to a judge model as A and B in random order, without the system names. The
judge scores each from 1 to 5 for a spoken assistant (correct, helpful, natural
to hear, as long as the instruction allows) and names the better one.

The judge is DeepSeek V4 Pro. The first system answers some turns with a model
from the same family, so a preference for its own style cannot be ruled out;
the per-item scores and reasons are kept so that the verdicts can be audited.
Only reply texts are judged. Voice quality and timing are not.
"""

import argparse
import asyncio
import json
import random
import re
import statistics
from pathlib import Path

import httpx

from server.config import ROOT, env
from tools.duplex import scenarios
from tools.duplex.report import completer

RUBRIC = """你是语音助手质量评审。下面是用户对语音助手说的一句话，以及两个不同助手的口头回答（A 和 B，已转成文字）。
助手被要求“用自然、简洁的口语回答，通常一到三句话；用户明确要求详细说明时可以多说几句”。回答会被朗读出来。

请分别给 A 和 B 打 1 到 5 分（5 最好），综合考虑：
- 内容是否正确、是否真正回应了用户的话（有事实或计算错误的最多 2 分）；
- 是否适合听：口语化、直接、不啰嗦，没有书面格式；
- 长度是否符合要求（没有被要求详细时，明显过长要扣分）。
回答若在句子中间结束，是因为用户打断了它或录制到此为止，不要因此扣分。

只输出一行 JSON：{"A": 分数, "B": 分数, "better": "A" 或 "B" 或 "tie", "reason": "一句话理由"}"""


def key():
    value = env("DEEPSEEK_API_KEY")
    if not value:
        text = (ROOT / "security_info.md").read_text("utf-8") if (ROOT / "security_info.md").is_file() else ""
        found = re.search(r"Deepseek Key\s*\n(\S+)", text)
        value = found.group(1) if found else ""
    if not value:
        raise SystemExit("DEEPSEEK_API_KEY is not configured")
    return value


def replies(folder):
    """{(scenario, round, turn label): (user said, reply text)} for turns with a reply."""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        row = json.loads(path.read_text("utf-8"))
        result = row.get("result") or {}
        name, number = row["scenario"], row["round"]
        complete = completer(row)  # the stored text may predate the service's final caption
        for index, turn in enumerate(result.get("turns", [])):
            if turn.get("reply") and turn.get("said") and not turn.get("took_over"):
                out[(name, number, index)] = (turn["said"], complete(turn["reply"]))
        if name.startswith("interrupt") and result.get("new_reply"):
            out[(name, number, 0)] = (result["said"], complete(result["new_reply"]))
        if name == "resume" and result.get("resumed_reply"):
            said = " / ".join(text for _, text in scenarios._RESUME)
            out[(name, number, 0)] = ("（三句话依次是）" + said, complete(result["resumed_reply"]))
    return out


async def judge(client, item, seed):
    said, first, second = item["said"], item["first"], item["second"]
    swap = random.Random(seed).random() < 0.5
    a, b = (second, first) if swap else (first, second)
    body = {
        "model": "deepseek-v4-pro",
        "temperature": 0,
        "max_tokens": 2000,
        "messages": [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": json.dumps({"用户说": said, "A": a, "B": b}, ensure_ascii=False)},
        ],
    }
    for _ in range(3):
        try:
            response = await client.post("/chat/completions", json=body)
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
            verdict = json.loads(re.search(r"\{.*\}", text, re.S)[0])
            scores = (verdict["B"], verdict["A"]) if swap else (verdict["A"], verdict["B"])
            better = verdict.get("better", "tie")
            winner = "tie" if better == "tie" else ("second" if (better == "A") == swap else "first")
            return {**item, "first_score": scores[0], "second_score": scores[1], "winner": winner, "reason": verdict.get("reason", "")}
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):  # OSError: a TLS record error in transit
            await asyncio.sleep(2)
    return {**item, "winner": None}


async def main(first, second, out, limit):
    a, b = replies(first), replies(second)
    shared = sorted(set(a) & set(b))
    if limit:
        random.Random(7).shuffle(shared)
        shared = sorted(shared[:limit])
    items = [
        {"id": f"{name}/{number}/{index}", "said": a[(name, number, index)][0], "first": a[(name, number, index)][1], "second": b[(name, number, index)][1]}
        for name, number, index in shared
    ]
    headers = {"Authorization": "Bearer " + key()}
    gate = asyncio.Semaphore(6)
    async with httpx.AsyncClient(base_url="https://api.deepseek.com", headers=headers, timeout=120, trust_env=False) as client:

        async def one(index, item):
            async with gate:
                return await judge(client, item, 1000 + index)

        rows = await asyncio.gather(*(one(i, item) for i, item in enumerate(items)))
    scored = [r for r in rows if r.get("winner")]
    summary = {
        "first": str(first),
        "second": str(second),
        "pairs": len(scored),
        "first_mean": round(statistics.mean(r["first_score"] for r in scored), 2) if scored else None,
        "second_mean": round(statistics.mean(r["second_score"] for r in scored), 2) if scored else None,
        "first_better": sum(r["winner"] == "first" for r in scored),
        "second_better": sum(r["winner"] == "second" for r in scored),
        "ties": sum(r["winner"] == "tie" for r in scored),
    }
    by_group = {}
    for r in scored:
        group = r["id"].split("/")[0].rstrip("0123456789")
        g = by_group.setdefault(group, {"pairs": 0, "first": 0.0, "second": 0.0})
        g["pairs"] += 1
        g["first"] += r["first_score"]
        g["second"] += r["second_score"]
    summary["by_scenario"] = {k: {"pairs": v["pairs"], "first_mean": round(v["first"] / v["pairs"], 2), "second_mean": round(v["second"] / v["pairs"], 2)} for k, v in sorted(by_group.items())}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if out:
        Path(out).write_text(json.dumps({"summary": summary, "items": rows}, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    options = parser.parse_args()
    asyncio.run(main(options.first, options.second, options.out, options.limit))
