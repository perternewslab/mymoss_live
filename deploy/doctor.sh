#!/usr/bin/env bash
# Read-only look at a GPU host: can 小芽 Live be installed here, and what state is it in?
#
#   deploy/gpu.sh doctor        from the development machine (works before the first sync)
#   bash deploy/doctor.sh       on the host
#
# Changes nothing. Prints the names of settings, never their values.
# Exit status 0 when nothing blocks installing and running the standard setup, 1 otherwise.
set -uo pipefail

BASE=${LIVE_BASE:-/opt/live}
APP=$BASE/app
NEED_VRAM_MB=30000   # the standard setup holds 24.7 GB; a 24 GB card is too small for it
NEED_DISK_GB=30      # 24.6 GB installed, plus room to download and build
blockers=0

section() { printf '\n== %s\n' "$*"; }
ok() { printf '  ok       %s\n' "$*"; }
note() { printf '  note     %s\n' "$*"; }
bad() { printf '  BLOCKED  %s\n' "$*"; blockers=$((blockers + 1)); }
have() { command -v "$1" >/dev/null 2>&1; }

section "host"
[ -r /etc/os-release ] && . /etc/os-release
ok "${PRETTY_NAME:-unknown system}, $(uname -m), user $(id -un), $(nproc) cores, $(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo) GB memory"
[ "$(uname -m)" = x86_64 ] || note "only x86_64 was tested"
[ "$(id -u)" = 0 ] || note "not root: $BASE must be writable by $(id -un), and code written by background tasks runs as this user"

section "graphics card"
if have nvidia-smi; then
  card=0
  while IFS=, read -r name driver total used; do
    total=${total// /}; used=${used// /}
    if [ "$card" -gt 0 ]; then
      note "also present:$name, $total MiB (only a single card was tested)"
    elif [ "${total:-0}" -ge "$NEED_VRAM_MB" ]; then
      ok "$name, driver$driver, $total MiB in total, $used MiB in use"
      gpu_free=$((total - used))
    else
      bad "$name has $total MiB; the standard setup needs about 25 GB (see the manual, section on smaller cards)"
    fi
    card=$((card + 1))
  done < <(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader,nounits)
else
  bad "nvidia-smi not found: no NVIDIA driver"
fi
if have nvcc; then ok "CUDA toolkit: $(nvcc --version | tail -1)"; else bad "nvcc not found: the CUDA toolkit is needed to compile llama.cpp"; fi

section "disk"
place=$BASE
while [ ! -d "$place" ]; do place=$(dirname "$place"); done
free_gb=$(df -BG --output=avail "$place" | tail -1 | tr -dc 0-9)
if [ -x "$BASE/venv/bin/python" ]; then
  ok "$free_gb GB free under $place; installed: $(du -sh "$BASE/venv" "$BASE/venv-tts" "$BASE/models" "$BASE/llama.cpp" 2>/dev/null | awk '{printf "%s %s  ", $1, $2}')"
elif [ "$free_gb" -ge "$NEED_DISK_GB" ]; then
  ok "$free_gb GB free under $place (a fresh install takes about 25 GB)"
else
  bad "$free_gb GB free under $place; a fresh install needs $NEED_DISK_GB GB"
fi

section "tools"
for item in "uv:curl -LsSf https://astral.sh/uv/install.sh | sh" "git:apt-get install -y git" "cmake:apt-get install -y cmake" \
  "ninja:apt-get install -y ninja-build" "g++:apt-get install -y build-essential" "tmux:apt-get install -y tmux" \
  "curl:apt-get install -y curl" "openssl:apt-get install -y openssl"; do
  tool=${item%%:*}
  if have "$tool"; then ok "$tool"; else bad "$tool is missing ($(printf '%s' "${item#*:}"))"; fi
done

section "network (needed to install; the hosted model also at run time)"
cloud=$(grep -s '^LIVE_CLOUD_URL=' "$APP/.env.local" | cut -d= -f2-)
for url in "${HF_ENDPOINT:-https://huggingface.co}" https://github.com https://pypi.org https://download.pytorch.org/whl/ "${cloud:-https://api.deepseek.com}"; do
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$url" 2>/dev/null)
  if [ "${code:-000}" != 000 ]; then ok "$url answers ($code)"; else note "$url does not answer within 8 s"; fi
done

section "installation under $BASE"
check() { if [ -e "$2" ]; then ok "$1"; else note "$1: not installed yet"; fi; }
check "main environment" "$BASE/venv/bin/python"
check "synthesis environment" "$BASE/venv-tts/bin/python"
check "llama.cpp server" "$BASE/llama.cpp/build/bin/llama-server"
check "recognition model" "$BASE/models/Qwen3-ASR-1.7B/model-00001-of-00002.safetensors"
check "synthesis model" "$BASE/models/VoxCPM2/model.safetensors"
check "local language model" "$BASE/models/qwen35-9b/Qwen3.5-9B-Q6_K.gguf"
check "its vision projector" "$BASE/models/qwen35-9b/mmproj-F16.gguf"
check "turn and voice-activity models" "$BASE/models/smart-turn-v3/smart-turn-v3.2-cpu.onnx"
check "checkout" "$APP/server/live_gateway.py"

section "settings in $APP/.env.local (names only)"
if [ -f "$APP/.env.local" ]; then
  names=$(sed -nE 's/^([A-Z_]+)=.+/\1/p' "$APP/.env.local" | tr '\n' ' ')
  ok "${names:-none set}"
  grep -q '^DEEPSEEK_API_KEY=.' "$APP/.env.local" || note "no hosted-model key: every answer will come from the local model"
else
  note "no .env.local yet (deploy/gpu.sh secrets writes the hosted-model key)"
fi

section "services"
running=0
for name in llm asr tts gateway; do
  if have tmux && tmux has-session -t "live-$name" 2>/dev/null; then ok "$name is running"; running=$((running + 1)); else note "$name is not running"; fi
done
if [ "$running" -gt 0 ] && have ss; then
  ok "listening: $(ss -ltnH 2>/dev/null | awk '{print $4}' | grep -E ':(1877[0-9]|1878[0-9])$' | sort | tr '\n' ' ')"
fi
if [ "$running" = 0 ] && [ "${gpu_free:-99999}" -lt 25500 ]; then
  note "only $gpu_free MiB of graphics memory are free while none of these services is running: another program is using the card (nvidia-smi shows which), and these services need about 25 GB"
fi
if [ -f "$APP/data/live-gateway/token.txt" ] && have curl; then
  health=$(curl -s -m 5 -H "Authorization: Bearer $(cat "$APP/data/live-gateway/token.txt")" http://127.0.0.1:18770/v1/health 2>/dev/null)
  if [ -n "$health" ]; then ok "gateway health: $health"; else note "the gateway does not answer on 127.0.0.1:18770"; fi
fi

section "verdict"
if [ "$blockers" -gt 0 ]; then
  echo "  $blockers thing(s) marked BLOCKED must be resolved first."
  exit 1
fi
installed=0
[ -x "$BASE/llama.cpp/build/bin/llama-server" ] && [ -e "$BASE/models/VoxCPM2/model.safetensors" ] && [ -x "$BASE/venv-tts/bin/python" ] && installed=1
if [ "$installed" = 1 ] && [ "$running" = 4 ]; then echo "  Installed and running."
elif [ "$installed" = 1 ]; then echo "  Installed; start it with deploy/gpu.sh start."
else
  echo "  Ready to install: deploy/gpu.sh sync, secrets, setup."
  # Session names and ports are fixed, so one host runs one installation at a time.
  [ "$running" = 0 ] || echo "  Services are already running on this host from another directory; stop them before starting this one."
fi
