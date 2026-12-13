"""Check the original local assets, historical sources and paired measurements offline."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive"
ARCHIVE_SHA256 = "ca091e788a74546d91c7cb2a6e67ee6f4c5ca3c0071df77d65088447477a5923"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    records = json.loads((ARCHIVE / "assets.json").read_text("utf-8"))
    total = 0
    for name, info in records.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT / "data"):
            raise ValueError("Unexpected asset location")
        if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            raise ValueError(f"Asset changed since migration: {name}")
        total += info["bytes"]
    print(f"Verified {len(records)} original assets, {total:,} bytes")
    path = ARCHIVE / "family-pilot.zip"
    if digest(path) != ARCHIVE_SHA256:
        raise ValueError("Source snapshot changed")
    with ZipFile(path) as backup:
        if backup.testzip():
            raise ValueError("Damaged snapshot")
        report = json.loads((ROOT / "docs/live-retest/release.json").read_text("utf-8"))
        source = report["server_source_sha256"]
        for name, original in source.items():
            if hashlib.sha256(backup.read("family/server/" + name)).hexdigest() != original:
                raise ValueError(f"Source mismatch: {name}")
        print(f"Verified {len(backup.namelist())} archived files and {len(source)} original module hashes")


if __name__ == "__main__":
    verify()
