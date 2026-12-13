"""Install or maintain the optional local visual assistant on Windows x64.

Run from the project root with python -m tools.setup_vision install after setup_brain install.
No cloud inference or model hub credentials are required.
"""

import argparse
import asyncio
import hashlib
import os
import secrets
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import local_vision as vision  # noqa: E402

SOURCE = (
    "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/1cd86afb9a95c410a6038ab3b40d8b578c892266/"
)
ASSETS = {
    vision.MODEL: (2497281664, "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"),
    vision.PROJECTOR: (836180256, "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331"),
}


def _verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _fetch(path, size, digest):
    if not _verified(path, size, digest):
        partial = path.with_suffix(".gguf.part")
        print("Downloading", path.name, flush=True)
        subprocess.run(
            [
                "curl.exe",
                "--disable",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--location",
                "--fail",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--limit-rate",
                "12M",
                "--max-filesize",
                str(size),
                "--connect-timeout",
                "15",
                "--max-time",
                "1800",
                "--output",
                partial,
                SOURCE + path.name,
            ],
            check=True,
        )
        if not _verified(partial, size, digest):
            raise SystemExit(f"SHA-256 or size mismatch for {path.name}")
        partial.replace(path)
    print("Verified", path.name, flush=True)


def install():
    if os.name != "nt" or not vision.EXE.is_file():
        raise SystemExit("Run python -m tools.setup_brain install on Windows x64 first.")
    vision.HOME.mkdir(parents=True, exist_ok=True)
    for path, (size, digest) in ASSETS.items():
        _fetch(path, size, digest)
    if not vision.KEY.exists():
        with vision.KEY.open("x", encoding="ascii") as stream:
            stream.write(secrets.token_hex(32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "check", "start", "stop"))
    args = parser.parse_args()
    if args.action == "install":
        install()
    elif args.action == "check":
        print("Installed:", vision.configured(), "Running:", vision.running())
        if not vision.configured() or not vision.running():
            raise SystemExit(1)
    elif args.action == "start":
        asyncio.run(vision.warmup())
        print(f"Ready on 127.0.0.1:{vision.PORT}")
    else:
        vision.stop()


if __name__ == "__main__":
    main()
