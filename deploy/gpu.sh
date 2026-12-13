#!/usr/bin/env bash
# Drive the GPU host from the development machine.
#
#   deploy/gpu.sh sync              copy the checkout to the host (code only, no data or secrets)
#   deploy/gpu.sh secrets           write the hosted-model key to the host's private .env.local
#   deploy/gpu.sh setup             install environments and models on the host
#   deploy/gpu.sh start|stop|restart|status [llm|asr|tts|gateway|all]
#   deploy/gpu.sh logs <service>    follow one service log
#   deploy/gpu.sh tunnel            forward the gateway to http://127.0.0.1:18770 on this machine
#   deploy/gpu.sh open              print the one-time browser login link (use with the tunnel)
#   deploy/gpu.sh token             print the service bearer for API clients
#   deploy/gpu.sh run <command>     run a command in the host checkout
#
# The host comes from LIVE_GPU_HOST / LIVE_GPU_PORT, or from the ssh line in the
# private security_info.md at the project root.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BASE=${LIVE_BASE:-/opt/live}
if [ -z "${LIVE_GPU_HOST:-}" ] && [ -f "$ROOT/security_info.md" ]; then
  line=$(grep -m1 -E '^ssh ' "$ROOT/security_info.md" || true)
  LIVE_GPU_HOST=$(sed -E 's/.* ([A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+).*/\1/' <<<"$line")
  LIVE_GPU_PORT=$(sed -nE 's/.*-p ([0-9]+).*/\1/p' <<<"$line")
fi
: "${LIVE_GPU_HOST:?set LIVE_GPU_HOST=user@host}"
PORT=${LIVE_GPU_PORT:-22}
SSH=(ssh -p "$PORT" -o BatchMode=yes -o ServerAliveInterval=30 "$LIVE_GPU_HOST")

case ${1:-} in
  sync)
    tar -C "$ROOT" --exclude=.git --exclude=.venv --exclude=data --exclude=__pycache__ --exclude='*.pyc' \
      --exclude=security_info.md --exclude=.env.local --exclude='archive/*.zip' --exclude=.ruff_cache -czf - . |
      "${SSH[@]}" "mkdir -p $BASE/app && tar -C $BASE/app -xzf - && echo synced to $BASE/app" ;;
  secrets)
    key=${DEEPSEEK_API_KEY:-$(grep -A1 -i 'deepseek key' "$ROOT/security_info.md" | tail -1 | tr -d '[:space:]')}
    [ -n "$key" ] || { echo "no hosted-model key found"; exit 1; }
    printf 'DEEPSEEK_API_KEY=%s\n' "$key" |
      "${SSH[@]}" "umask 077 && cat > $BASE/app/.env.local && echo wrote $BASE/app/.env.local" ;;
  setup) "${SSH[@]}" "cd $BASE/app && bash deploy/setup_gpu.sh" ;;
  start | stop | restart | status) "${SSH[@]}" "cd $BASE/app && bash deploy/services.sh $*" ;;
  logs) "${SSH[@]}" "tail -n 80 -f $BASE/logs/${2:?service}.log" ;;
  tunnel)
    echo "Gateway available at http://127.0.0.1:${LIVE_LOCAL_PORT:-18770}/ while this command runs."
    exec ssh -p "$PORT" -N -o ServerAliveInterval=30 -L "${LIVE_LOCAL_PORT:-18770}:127.0.0.1:18770" "$LIVE_GPU_HOST" ;;
  open)
    link=$("${SSH[@]}" "sed -nE 's/.*url=([^\"]+)\".*/\1/p' $BASE/app/data/live-gateway/open.html" 2>/dev/null)
    [ -n "$link" ] || { echo "gateway is not running"; exit 1; }
    echo "With 'deploy/gpu.sh tunnel' running, open this one-time link in Chrome or Edge:"; echo "  $link" ;;
  token) "${SSH[@]}" "cat $BASE/app/data/live-gateway/token.txt" 2>/dev/null ;;
  run) shift; "${SSH[@]}" "cd $BASE/app && export LIVE_MODELS=$BASE/models LIVE_DATA=$BASE/app/data && $*" ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
