"""Install or manage the loopback-only Windows x64/CUDA 13.5 teach-back model."""

import argparse
import asyncio
import hashlib
import os
import secrets
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import local_brain as brain  # noqa: E402

RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{brain.BUILD}/"
WEIGHTS = (
    "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/"
    "a06e946bb6b655725eafa393f4a9745d460374c9/"
)
ASSETS = {
    RELEASE
    + f"llama-{brain.BUILD}-bin-win-cuda-13.5-x64.zip": "a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a",
    RELEASE
    + "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    WEIGHTS + brain.MODEL.name: "cd7b21b38b3e71400587c184b6a9b04d3beb4d13fdae6464d4075dee4f1bc5ad",
}


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _asset(url, expected):
    target = brain.HOME / url.rsplit("/", 1)[1]
    if target.is_file() and _digest(target) == expected:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    print("Downloading", target.name, flush=True)
    subprocess.run(
        [
            "curl.exe",
            "--disable",
            "--proto",
            "=https",
            "--location",
            "--fail",
            "--retry",
            "3",
            "--connect-timeout",
            "15",
            "--max-time",
            "1800",
            "--output",
            partial,
            url,
        ],
        check=True,
    )
    if _digest(partial) != expected:
        raise SystemExit(f"SHA-256 mismatch for {target.name}, installation stopped.")
    partial.replace(target)
    return target


def _extract(path):
    # Verify against the pinned archives, including when re-running over an existing install.
    with zipfile.ZipFile(path) as bundle:
        for item in bundle.infolist():
            if item.filename.endswith(".exe") and item.filename != brain.EXE.name:
                continue
            if len(Path(item.filename).parts) != 1 or item.is_dir():
                continue
            dest = brain.EXE.parent / item.filename
            if dest.is_file():
                with bundle.open(item) as source:
                    if _digest(dest) == hashlib.file_digest(source, "sha256").hexdigest():
                        continue
            if brain._running():
                raise SystemExit("Stop the local helper before reinstalling its binaries.")
            bundle.extract(item, brain.EXE.parent)


def install():
    if os.name != "nt" or os.getenv("PROCESSOR_ARCHITECTURE", "").upper() != "AMD64":
        raise SystemExit("This build targets Windows x64 with NVIDIA CUDA 13.5 support.")
    brain.HOME.mkdir(parents=True, exist_ok=True)
    for url, expected in ASSETS.items():
        path = _asset(url, expected)
        if path.suffix == ".zip":
            _extract(path)
        print("SHA-256 OK", path.name)
    if not brain.KEY.exists():
        with brain.KEY.open("x", encoding="ascii") as handle:
            handle.write(secrets.token_hex(32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "start", "check", "stop"))
    action = parser.parse_args().action
    if action == "install":
        install()
    elif action == "stop":
        brain.stop()
    elif action == "check":
        print(f"Installed: {brain.configured()}, running: {brain._running()}")
        if not brain.configured() or not brain._running():
            raise SystemExit(1)
    else:
        try:
            asyncio.run(brain.warmup())
        except brain.BrainError as exc:
            raise SystemExit(str(exc)) from None
        print(f"Ready on 127.0.0.1:{brain.PORT}")


if __name__ == "__main__":
    main()
