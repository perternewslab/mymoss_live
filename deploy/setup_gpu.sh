#!/usr/bin/env bash
# Install 小芽 Live on a Linux GPU host: two Python environments, llama.cpp built with CUDA, and the models.
# Run it on the host from the synced checkout (deploy/gpu.sh setup does that):
#
#   bash deploy/setup_gpu.sh
#
# Safe to run again: finished steps are skipped, so an interrupted run is continued by running it once more.
# Takes about 25 GB of disk, of which 17 GB are downloaded models. Running the result takes about 25 GB of
# graphics memory. Check a host beforehand with deploy/doctor.sh.
#
# Everything is installed at the versions this project was verified with: the packages in
# deploy/constraints-*.txt, and the llama.cpp commit and model revisions named below. Set HF_ENDPOINT to a
# mirror where huggingface.co cannot be reached.
set -euo pipefail

BASE=${LIVE_BASE:-/opt/live}
APP=$BASE/app
MODELS=$BASE/models
LLAMA_CPP_REF=${LLAMA_CPP_REF:-b344b48b1fd6c54eaaf976d1743f7f0459e5d196}
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$BASE/hf HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$BASE" "$MODELS" "$APP/data/run" "$BASE/logs"

step() { printf '\n== %s\n' "$*"; }

step "tools"
missing=""
for tool in uv git cmake ninja g++ tmux nvcc nvidia-smi; do
  command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
done
if [ -n "$missing" ]; then
  echo "missing:$missing"
  echo "deploy/doctor.sh says how to install each of them. Then run this script again."
  exit 1
fi
echo "all present"

step "main environment (recognition, gateway)"
if [ ! -x "$BASE/venv/bin/python" ]; then
  uv venv --python 3.12 "$BASE/venv"
  # The build of PyTorch is chosen to match the CUDA version of this host's driver.
  UV_TORCH_BACKEND=auto uv pip install --python "$BASE/venv/bin/python" torch==2.15.0 torchaudio==2.11.1
fi
uv pip install --python "$BASE/venv/bin/python" --no-deps qwen-asr==0.0.6
uv pip install --python "$BASE/venv/bin/python" -c "$APP/deploy/constraints-main.txt" \
  "transformers==4.57.6" "accelerate==1.12.0" nagisa==0.2.11 soynlp==0.0.493 qwen-omni-utils pytz \
  librosa soundfile huggingface_hub hf_transfer onnxruntime numpy soxr pillow av \
  -r "$APP/requirements.txt"

step "synthesis environment (shares torch with the main one)"
if [ ! -x "$BASE/venv-tts/bin/python" ]; then
  uv venv --python 3.12 "$BASE/venv-tts"
  echo "$BASE/venv/lib/python3.12/site-packages" > "$BASE/venv-tts/lib/python3.12/site-packages/_base.pth"
fi
uv pip install --python "$BASE/venv-tts/bin/python" --no-deps voxcpm==2.0.3
uv pip install --python "$BASE/venv-tts/bin/python" -c "$APP/deploy/constraints-tts.txt" \
  "transformers==5.0.0" "safetensors==0.6.2" "einops==0.8.1" inflect addict wetext simplejson sortedcontainers

step "llama.cpp with CUDA"
if [ ! -x "$BASE/llama.cpp/build/bin/llama-server" ]; then
  if [ ! -d "$BASE/llama.cpp/.git" ]; then
    git init -q "$BASE/llama.cpp"
    git -C "$BASE/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp.git
  fi
  git -C "$BASE/llama.cpp" fetch -q --depth 1 origin "$LLAMA_CPP_REF"
  git -C "$BASE/llama.cpp" checkout -q FETCH_HEAD
  cmake -S "$BASE/llama.cpp" -B "$BASE/llama.cpp/build" -G Ninja -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build "$BASE/llama.cpp/build" --target llama-server -j "$(nproc)"
fi
echo "llama.cpp $(git -C "$BASE/llama.cpp" rev-parse --short HEAD 2>/dev/null || echo "(existing build)")"

step "models"
"$BASE/venv/bin/python" - <<PY
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

models = Path("$MODELS")
# Repository revisions this project was verified with.
ASR = ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")
TTS = ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd")
TURN = ("pipecat-ai/smart-turn-v3", "f766f81d3cfdf7737ac64aad813d91bbfd56bf93")
LLM = ("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5")


def have(path):
    return (models / path).exists()


if not have("Qwen3-ASR-1.7B/model-00001-of-00002.safetensors"):
    snapshot_download(ASR[0], revision=ASR[1], local_dir=models / "Qwen3-ASR-1.7B")
if not have("VoxCPM2/model.safetensors"):
    snapshot_download(TTS[0], revision=TTS[1], local_dir=models / "VoxCPM2")
if not have("smart-turn-v3/smart-turn-v3.2-cpu.onnx"):
    snapshot_download(TURN[0], revision=TURN[1], local_dir=models / "smart-turn-v3", allow_patterns=["smart-turn-v3.2-cpu.onnx"])
for name in ("Qwen3.5-9B-Q6_K.gguf", "mmproj-F16.gguf"):
    if not have("qwen35-9b/" + name):
        hf_hub_download(LLM[0], name, revision=LLM[1], local_dir=models / "qwen35-9b")
if not have("silero_vad.onnx"):
    import urllib.request

    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
        models / "silero_vad.onnx",
    )
print("models ready:", sorted(p.name for p in models.iterdir()))
PY

step "done"
df -h "$BASE" | tail -1
