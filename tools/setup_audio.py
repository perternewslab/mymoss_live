"""Install the optional voice models explicitly. The live server never downloads them.

Run from the project root after installing requirements.txt and requirements-audio.txt:
    .venv/Scripts/python -m tools.setup_audio
"""

import hashlib
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import local_audio  # noqa: E402

ORIGIN = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
# Pin upstream release assets before either extracting or loading native model data.
ASSETS = {
    local_audio.VAD: ("asr-models", "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
    local_audio.ASR: ("asr-models", "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"),
    local_audio.TTS: ("tts-models", "e58351ed7149f290a54534538badd4077cdbe6fddc964b24d0bee870415d1514"),
}


def _download(url: str, target: Path, expected: str):
    digest = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=90) as response, target.open("wb") as file:
        response.raise_for_status()
        for chunk in response.iter_bytes(256 * 1024):
            file.write(chunk)
            digest.update(chunk)
            if file.tell() > 200_000_000:
                raise ValueError("Model download exceeds expected size")
    if digest.hexdigest() != expected:
        raise ValueError(f"Model checksum mismatch for {target.name}")


def install(model: str):
    tag, expected = ASSETS[model]
    root = local_audio.BASE
    root.mkdir(exist_ok=True, parents=True)
    print(f"Installing {model}", flush=True)
    files = local_audio.FILES.get(model)
    with TemporaryDirectory(dir=root) as tmp:
        artifact = Path(tmp) / (model + ".tar.bz2" if files else model)
        _download(f"{ORIGIN}/{tag}/{artifact.name}", artifact, expected)
        if not files:
            artifact.replace(root / model)
            return
        # Only unpack the selected data files, never archive paths or bundled scripts.
        names = (*files, "LICENSE", "README.md")
        wanted = {f"{model}/{name}": name for name in names}
        with tarfile.open(artifact, "r|bz2") as archive:
            for member in archive:
                if member.isfile() and member.name in wanted:
                    target = Path(tmp) / wanted.pop(member.name)
                    with archive.extractfile(member) as data, target.open("wb") as f:
                        shutil.copyfileobj(data, f)
        if wanted:
            raise ValueError("Incomplete model archive")
        (root / model).mkdir(exist_ok=True)
        for name in names:
            (Path(tmp) / name).replace(root / model / name)


if __name__ == "__main__":
    for model_name in ASSETS:
        install(model_name)
    local_audio.warmup()
    print("Local speech models ready.")
