"""Replay the 16 fixed scenarios on the installed gateway, always locally in normal mode."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from tools import transfer_live as extra
from tools.export_retest import OUTPUT, material, read
from tools.retest_live import CASES, ROOT, challenge, measure
from tools.score_retest import distribution, pass_case


async def run(folder):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = read(OUTPUT / "evidence.json")["materials"]
    result = {}
    for suite, cases, samples in (
        ("regression", CASES, challenge.clips),
        ("transfer", extra.CASES, extra.clips),
    ):
        rows = []
        for case in cases:
            clips = samples(case)
            sign = material(case, clips)["sha256"]
            if sign != manifest[case.name]["sha256"]:
                raise ValueError("Inputs differ from the reference comparison")
            path = folder / f"1-{case.name}.json"
            if not path.exists():
                row = await measure("gateway", case, 1, folder, clips)
                path.write_text(json.dumps(row, ensure_ascii=False, indent=2), "utf-8")
            row = read(path)
            if row["sha256"] != sign or row["case"] != case.name or row.get("pace", "normal") != "normal":
                raise ValueError("Mismatched release recording")
            row["passed"] = bool(pass_case(row, case))
            rows.append(row)
            print(suite, case.name, row["passed"], row.get("first_ms"), flush=True)
        result[suite] = {
            "planned": len(rows),
            "passed": sum(r["passed"] for r in rows),
            "first_ms": distribution(t for r in rows if r["passed"] for t in r["first_ms"]),
            "records": rows,
        }
    return result


def snapshot():
    source = Path(__file__).resolve().parents[1] / "server"
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source.glob("*.py"))
        if path.stem.startswith(("live", "local_", "companion", "moss"))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    before = snapshot()
    if args.folder is None:
        build = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()[:12]
        args.folder = ROOT / ("release-" + build)
    version = args.folder / "source.json"
    if version.exists() and read(version) != before:
        parser.error("Code changed. Select a fresh --folder and restart the local gateway.")
    args.folder.mkdir(parents=True, exist_ok=True)
    version.write_text(json.dumps(before, indent=2), "utf-8")
    result = asyncio.run(run(args.folder))
    if before != snapshot():
        parser.error("Code changed during replay.")
    report = {"server_source_sha256": before, "pace": "normal", **result}
    (args.out or args.folder / "release.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf-8"
    )
