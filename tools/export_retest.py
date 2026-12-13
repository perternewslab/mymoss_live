"""Export the fixed synthetic comparison. No key files, microphones or network are used."""

import argparse
import hashlib
import json
from pathlib import Path

from tools import score_retest as score
from tools import transfer_live as extra
from tools.retest_live import CASES, ROOT, challenge

OUTPUT = Path(__file__).resolve().parents[1] / "docs/live-retest"


def material(case, clips):
    digest = hashlib.sha256(case.prompt.encode())
    for clip in clips:
        digest.update(hashlib.sha256(clip).digest())
    return {
        "case": case.name,
        "prompt": case.prompt,
        "lines": case.lines,
        "voice": case.voice,
        "pcm16_16k_sha256": [hashlib.sha256(c).hexdigest() for c in clips],
        "sha256": digest.hexdigest(),
    }


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def extra_results(folder, providers, samples):
    rows = []
    for case in extra.CASES:
        group = {}
        for label in providers:
            row = read(folder / label / f"1-{case.name}.json")
            if row["case"] != case.name or row["sha256"] != samples[case.name]["sha256"]:
                raise ValueError("Transfer prompt or recording changed")
            group[label] = {**row, "passed": bool(score.pass_case(row, case))}
        rows.append(group)
    return rows


def build(folder):
    reports, rows = score.evaluate(folder)
    samples = {c.name: material(c, challenge.clips(c)) for c in CASES}
    samples.update({c.name: material(c, extra.clips(c)) for c in extra.CASES})
    scores = score.graded(rows, folder)
    reviews = []
    for index in (1, 2):
        key, questions = score.blind(rows, index)
        if key != read(folder / f"key{index}.json") or json.loads(json.dumps(questions)) != read(
            folder / f"blind{index}.json"
        ):
            raise ValueError("Review inputs changed")
        reviews.append(
            {
                "judge": index,
                "gateway_side": key,
                "questions": questions,
                "ratings": read(folder / f"judge{index}.json"),
            }
        )
    reports["text_review"] = {
        "n": len(scores),
        "max_points": 2 * len(scores),
        "gateway": sum(r["gateway"] for r in scores),
        "moss": sum(r["moss"] for r in scores),
        "gateway_wins": sum(r["gateway"] > r["moss"] for r in scores),
        "ties": sum(r["gateway"] == r["moss"] for r in scores),
        "moss_wins": sum(r["gateway"] < r["moss"] for r in scores),
    }
    evidence = {"materials": samples, "regression": rows}
    for stage, labels in (("transfer", ("moss", "gateway")), ("cautious", ("gateway",))):
        evidence[stage] = group = extra_results(folder / stage, labels, samples)
        reports[stage] = {
            label: {
                "planned": len(group),
                "passed": sum(r[label]["passed"] for r in group),
                "metered_ms": sum(r[label].get("metered_ms") or 0 for r in group),
                "first_ms": score.distribution(
                    t for r in group if r[label]["passed"] for t in r[label]["first_ms"]
                ),
            }
            for label in labels
        }
    return {"summary": reports, "evidence": evidence, "review": reviews}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    artifacts = build(args.folder)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        path = args.out / f"{name}.json"
        content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.verify:
            if read(path) != json.loads(content):
                raise ValueError(f"{name} differs from the recorded comparison")
        else:
            path.write_text(content, "utf-8")
        print(name, len(content.encode()), "bytes")
