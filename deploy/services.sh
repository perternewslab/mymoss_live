#!/usr/bin/env bash
# Start, stop and inspect the 小芽 Live processes on the GPU host (each in its own tmux session).
#
#   bash deploy/services.sh start [llm|asr|tts|gateway|all]
#   bash deploy/services.sh stop  [..]
#   bash deploy/services.sh status
#   bash deploy/services.sh wait [seconds]     return once all four answer (default 240 s), or fail and show why
set -euo pipefail

BASE=${LIVE_BASE:-/opt/live}
APP=$BASE/app
LOGS=$BASE/logs
export LIVE_MODELS=$BASE/models LIVE_DATA=$APP/data
mkdir -p "$LOGS" "$APP/data/run"
cd "$APP"

COMMON="export LIVE_MODELS=$BASE/models LIVE_DATA=$APP/data HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error TQDM_DISABLE=1 PYTHONUNBUFFERED=1; cd $APP"

key() { "$BASE/venv/bin/python" -c "from server.config import $1; $1()" >/dev/null; }

start_one() {
  local name=$1
  tmux has-session -t "live-$name" 2>/dev/null && { echo "$name already running"; return; }
  case $name in
    llm)
      key llm_key
      tmux new-session -d -s live-llm "$COMMON; exec $BASE/llama.cpp/build/bin/llama-server \
        -m $BASE/models/qwen35-9b/Qwen3.5-9B-Q6_K.gguf --mmproj $BASE/models/qwen35-9b/mmproj-F16.gguf \
        --alias front -ngl 99 -c 65536 -np 8 --host 127.0.0.1 --port 18778 \
        --api-key-file $APP/data/run/llm.key --chat-template-kwargs '{\"enable_thinking\":false}' \
        --reasoning-budget 0 -fa on --no-webui >> $LOGS/llm.log 2>&1" ;;
    asr)
      key speech_key
      tmux new-session -d -s live-asr "$COMMON; exec $BASE/venv/bin/python -m server.speech.asr_worker >> $LOGS/asr.log 2>&1" ;;
    tts)
      key speech_key
      tmux new-session -d -s live-tts "$COMMON; exec $BASE/venv-tts/bin/python -m server.speech.tts_worker >> $LOGS/tts.log 2>&1" ;;
    gateway)
      tmux new-session -d -s live-gateway "$COMMON; exec $BASE/venv/bin/python -m server >> $LOGS/gateway.log 2>&1" ;;
    *) echo "unknown service $name"; exit 2 ;;
  esac
  echo "started $name"
}

stop_one() { tmux kill-session -t "live-$1" 2>/dev/null && echo "stopped $1" || true; }

targets() { if [ "${1:-all}" = all ]; then echo llm asr tts gateway; else echo "$@"; fi; }

case ${1:-status} in
  start) shift; for s in $(targets "$@"); do start_one "$s"; done ;;
  stop) shift; for s in $(targets "$@"); do stop_one "$s"; done ;;
  restart) shift; for s in $(targets "$@"); do stop_one "$s"; done; sleep 1; for s in $(targets "$@"); do start_one "$s"; done ;;
  status)
    for s in llm asr tts gateway; do
      if tmux has-session -t "live-$s" 2>/dev/null; then echo "$s: running"; else echo "$s: stopped"; fi
    done
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true
    for s in llm asr tts gateway; do [ -f "$LOGS/$s.log" ] && { echo "--- $s"; tail -n 3 "$LOGS/$s.log" | cut -c1-220; }; done ;;
  wait)
    # For scripts and agents: a definite answer instead of a guessed sleep. Models take a while to load.
    limit=${2:-240}
    deadline=$(($(date +%s) + limit))
    up() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
    token=$APP/data/live-gateway/token.txt
    while [ "$(date +%s)" -lt "$deadline" ]; do
      if up 18778 && up 18781 && up 18782 && up 18770 && [ -f "$token" ] &&
        curl -s -m 5 -H "Authorization: Bearer $(cat "$token")" http://127.0.0.1:18770/v1/health | grep -q '"voices"'; then
        echo "ready"
        exit 0
      fi
      sleep 2
    done
    echo "not ready after ${limit} s. Last lines of each log:"
    for s in llm asr tts gateway; do tail -n 2 "$LOGS/$s.log" 2>/dev/null | cut -c1-200 | sed "s/^/  $s: /"; done
    exit 1 ;;
  *) echo "usage: services.sh start|stop|restart|status|wait [llm|asr|tts|gateway|all]"; exit 2 ;;
esac
