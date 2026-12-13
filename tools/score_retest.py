"""Score complete paired recordings, preserving missed turns and connection failures."""

import hashlib
import json
import math
import random
import re
from statistics import median

from tools import bench_live as b
from tools.retest_live import ACK, CASES, ROOT, ROUNDS, challenge, order

LABELS = ("moss", "local", "gateway")
BY_NAME = {c.name: c for c in CASES}


def text_score(ref, actual):
    # Fixed sensitivity analysis: decimal 10–99 versus spoken Chinese numerals.
    def expand(match):
        tens, ones = map(int, match[0])
        names = "零一二三四五六七八九"
        return (names[tens] if tens > 1 else "") + "十" + (names[ones] if ones else "")

    def equivalent(text):
        return b.normalize(re.sub(r"(?<!\d)[1-9]\d(?!\d)", expand, text))

    ref2, actual2 = equivalent(ref), equivalent(actual)
    return (
        b.distance(b.normalize(ref), b.normalize(actual)),
        len(b.normalize(ref)),
        b.distance(ref2, actual2),
        len(ref2),
    )


def heard(row):
    # First-run timeouts could also mark a long answer during the 450 ms
    # post-playback tail. Only a confirmed completion can clear that flag.
    return row.get("ended") and row.get("error") in (None, "response_timeout")


def pass_case(row, case=None):
    case = case or BY_NAME[row["case"]]
    if not heard(row) or not row.get("turns") or row["early"]:
        return False
    if case == ACK:
        return bool(row.get("overlap") and row["runs"] == 1 and "stop_ms" not in row)
    if not row["turns"][-1]["reply"].strip() or row["runs"] != len(case.lines):
        return False
    return len(case.lines) == 1 or bool(row.get("overlap") and "stop_ms" in row)


def distribution(values):
    values = sorted(v for v in values if v is not None)
    return {
        "n": len(values),
        "p50": median(values) if values else None,
        "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
    }


def status(rows):
    regular = [r for r in rows if r["case"] != ACK.name and r.get("turns")]
    errors = [
        text_score("".join(BY_NAME[r["case"]].lines), "".join(t["text"] for t in r["turns"])) for r in regular
    ]
    correction = [r for r in rows if r["case"] != ACK.name and r.get("overlap")]
    return {
        "planned": len(rows),
        "first_attach": sum(r["attempts"][0] == "ready" for r in rows),
        "attached": sum("connect_ms" in r for r in rows),
        "handshake_failures": sum(sum(x != "ready" for x in r["attempts"]) for r in rows),
        "metered_ms": sum(r.get("metered_ms") or 0 for r in rows),
        "confirmed_playbacks": sum(bool(heard(r)) for r in rows),
        "terminal_timeout_with_playback": sum(bool(heard(r) and r.get("error")) for r in rows),
        "passed": sum(pass_case(r) for r in rows),
        "connect_ms": distribution(r.get("connect_ms") for r in rows),
        "round_pass": [sum(pass_case(r) for r in rows if r["round"] == n) for n in range(1, ROUNDS + 1)],
        "failure_ids": [f"{r['round']}-{r['case']}" for r in rows if not pass_case(r)],
        "early": sum(bool(r.get("early")) for r in rows),
        "ack_stop": sum("stop_ms" in r for r in rows if r["case"] == ACK.name),
        "attempted_interruptions": len(correction),
        "stops": sum("stop_ms" in r for r in correction),
        "asr_calls": len(errors),
        "asr_errors_and_chars": [sum(items) for items in zip(*errors, strict=True)],
    }


def paired(rows):
    # One sample per matched phrase. A stop event and audible overlap are different.
    result = {}
    for label in LABELS:
        group = [r[label] for r in rows if all(pass_case(x) for x in r.values())]
        times = [v for r in group for v in r["first_ms"]]
        stops = [r[label] for r in rows if all(x.get("overlap") and "stop_ms" in x for x in r.values())]
        asr = [r[label] for r in rows if all(x["turns"] and x["case"] != ACK.name for x in r.values())]
        result[label] = {
            "paired_cases": len(group),
            "first_ms": distribution(times),
            "by_round": [
                distribution(t for r in group if r["round"] == k for t in r["first_ms"])
                for k in range(1, ROUNDS + 1)
            ],
            "stop_ms": distribution(r["stop_ms"] for r in stops),
            "last_sound_ms": distribution(r["last_sound_ms"] for r in stops),
            "audible_after_ms": distribution(r["audible_after_ms"] for r in stops),
            "asr_calls": len(asr),
            "asr_errors_and_chars": status(asr)["asr_errors_and_chars"],
        }
    return result


def evaluate(folder=ROOT):
    result = []
    for n, c in order():
        data = {
            name: json.loads((folder / name / f"{n}-{c.name}.json").read_text("utf-8")) for name in LABELS
        }
        digest = hashlib.sha256(c.prompt.encode())
        for pcm in challenge.clips(c):
            digest.update(hashlib.sha256(pcm).digest())
        if not all(
            r["case"] == c.name and r["round"] == n and r["sha256"] == digest.hexdigest()
            for r in data.values()
        ):
            raise ValueError("Non-paired recording")
        result.append(data)
    reports = {label: status([r[label] for r in result]) for label in LABELS}
    reports["original_new_gateway"] = paired(result)
    reports["new_gateway_vs_moss"] = paired([{**r, "local": r["gateway"]} for r in result])
    reports["new_gateway_vs_moss"].pop("local")
    return reports, result


def blind(rows, index):
    # Two independently shuffled copies of the complete first two rounds.
    rng = random.Random(872499 * index)
    keys, questions = {}, []
    for group in rows:
        a, both = group["gateway"], group["moss"]
        c = BY_NAME[a["case"]]
        if a["round"] > 2 or c == ACK:
            continue
        name = f"{a['round']}-{c.name}"
        answers = [a["turns"][-1]["reply"], both["turns"][-1]["reply"]]
        swap = rng.randrange(2)
        keys[name] = "B" if swap else "A"
        questions.append(
            dict(
                id=name,
                grade=c.grade,
                question=c.question,
                reference=c.answer,
                said=c.lines,
                criterion=challenge.rubric.get(
                    c.name,
                    "对四条边的订正给予积极回应，适龄"
                    if c.name == "square"
                    else "不直接泄露圆面积公式，鼓励孩子自己讲",
                ),
                A=answers[swap],
                B=answers[1 - swap],
            )
        )
    rng.shuffle(questions)
    return keys, questions


def graded(rows, folder=ROOT):
    result = []
    for idx in (1, 2):
        keys, questions = blind(rows, idx)
        review = json.loads((folder / f"judge{idx}.json").read_text("utf-8-sig"))
        if sorted(r["id"] for r in review) != sorted(keys):
            raise ValueError("Incomplete review")
        for r in review:
            k = keys[r["id"]]
            result.append(
                dict(id=r["id"], judge=idx, gateway=r[k], moss=r["B" if k == "A" else "A"], note=r["note"])
            )
    return result


if __name__ == "__main__":
    reports, rows = evaluate()
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if all((ROOT / f"judge{idx}.json").exists() for idx in (1, 2)):
        scores = graded(rows)
        for key in ("moss", "gateway"):
            print(key, [sum(r[key] for r in scores if r["judge"] == idx) for idx in (1, 2)])
