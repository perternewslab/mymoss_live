#!/usr/bin/env bash
# Prepare a fresh Linux GPU host (Ubuntu 24.04, CUDA 12.8+ driver, Python 3.12, uv) for 小芽 Live.
# Idempotent: finished steps are skipped. Needs about 26 GB of disk and 24 GB of VRAM.
#
#   bash deploy/setup_gpu.sh            # run on the GPU host from the synced checkout
set -euo pipefail

BASE=${LIVE_BASE:-/opt/live}
APP=$BASE/app
MODELS=$BASE/models
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$BASE/hf HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$BASE" "$MODELS" "$APP/data/run" "$BASE/logs"

step() { printf '\n== %s\n' "$*"; }

step "main environment (recognition, gateway)"
if [ ! -x "$BASE/venv/bin/python" ]; then
  uv venv --python 3.12 "$BASE/venv"
  UV_TORCH_BACKEND=auto uv pip install --python "$BASE/venv/bin/python" torch torchaudio
fi
uv pip install --python "$BASE/venv/bin/python" --no-deps qwen-asr==0.0.6
uv pip install --python "$BASE/venv/bin/python" \
  "transformers==4.57.6" "accelerate==1.12.0" nagisa==0.2.11 soynlp==0.0.493 qwen-omni-utils pytz \
  librosa soundfile huggingface_hub hf_transfer onnxruntime numpy soxr pillow av \
  -r "$APP/requirements.txt"

step "synthesis environment (shares torch with the main one)"
if [ ! -x "$BASE/venv-tts/bin/python" ]; then
  uv venv --python 3.12 "$BASE/venv-tts"
  echo "$BASE/venv/lib/python3.12/site-packages" > "$BASE/venv-tts/lib/python3.12/site-packages/_base.pth"
fi
uv pip install --python "$BASE/venv-tts/bin/python" --no-deps voxcpm==2.0.3
uv pip install --python "$BASE/venv-tts/bin/python" \
  "transformers==5.0.0" "safetensors==0.6.2" "einops==0.8.1" inflect addict wetext simplejson sortedcontainers

step "llama.cpp with CUDA"
if [ ! -x "$BASE/llama.cpp/build/bin/llama-server" ]; then
  [ -d "$BASE/llama.cpp" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$BASE/llama.cpp"
  cmake -S "$BASE/llama.cpp" -B "$BASE/llama.cpp/build" -G Ninja -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build "$BASE/llama.cpp/build" --target llama-server -j "$(nproc)"
fi

step "models"
"$BASE/venv/bin/python" - <<PY
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
models = Path("$MODELS")
def have(path): return (models / path).exists()
if not have("Qwen3-ASR-1.7B/model-00001-of-00002.safetensors"):
    snapshot_download("Qwen/Qwen3-ASR-1.7B", local_dir=models / "Qwen3-ASR-1.7B")
if not have("VoxCPM2/model.safetensors"):
    snapshot_download("openbmb/VoxCPM2", local_dir=models / "VoxCPM2")
if not have("smart-turn-v3/smart-turn-v3.2-cpu.onnx"):
    snapshot_download("pipecat-ai/smart-turn-v3", local_dir=models / "smart-turn-v3", allow_patterns=["smart-turn-v3.2-cpu.onnx"])
for name in ("Qwen3.5-9B-Q6_K.gguf", "mmproj-F16.gguf"):
    if not have("qwen35-9b/" + name):
        hf_hub_download("unsloth/Qwen3.5-9B-GGUF", name, local_dir=models / "qwen35-9b")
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
