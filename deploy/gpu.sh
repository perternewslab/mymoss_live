#!/usr/bin/env bash
# Drive the GPU host from the development machine.
#
#   deploy/gpu.sh doctor            look at the host without changing it: can it run this, what state is it in
#   deploy/gpu.sh sync              copy the checkout to the host (code only, no data or secrets)
#   deploy/gpu.sh secrets           write the hosted-model key to the host's private .env.local
#   deploy/gpu.sh setup             install environments and models on the host (safe to repeat or to re-attach)
#   deploy/gpu.sh start|stop|restart|status [llm|asr|tts|gateway|all]
#   deploy/gpu.sh wait [seconds]    return once all four services answer, or fail and show the logs
#   deploy/gpu.sh logs <service> [lines|-f]   print the end of one log (also: setup) and return; -f follows it
#   deploy/gpu.sh tunnel            forward the gateway to http://127.0.0.1:18770 on this machine
#   deploy/gpu.sh open              print the one-time browser login link (use with the tunnel)
#   deploy/gpu.sh token             print the service bearer for API clients
#   deploy/gpu.sh phone [on|off]    open (or close) the HTTPS entrance for phones and print its link
#   deploy/gpu.sh run <command>     run a command in the host checkout
#
# The host comes from LIVE_GPU_HOST / LIVE_GPU_PORT, or from the ssh line in the
# private security_info.md at the project root. LIVE_BASE (default /opt/live) is where
# everything lives on the host. deploy/README.md is the step-by-step manual.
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
      "${SSH[@]}" "mkdir -p $BASE/app && tar -C $BASE/app --no-same-owner -xzf - && echo synced to $BASE/app" ;;
  doctor) "${SSH[@]}" "LIVE_BASE=$BASE ${HF_ENDPOINT:+HF_ENDPOINT=$HF_ENDPOINT} bash -s" < "$ROOT/deploy/doctor.sh" ;;
  secrets)
    key=${DEEPSEEK_API_KEY:-$(grep -s -A1 -i 'deepseek key' "$ROOT/security_info.md" | tail -1 | tr -d '[:space:]')}
    [ -n "$key" ] || { echo "no hosted-model key found: set DEEPSEEK_API_KEY or add it to security_info.md"; exit 1; }
    # The key travels on standard input and replaces only its own line: other settings in the file stay.
    printf 'DEEPSEEK_API_KEY=%s\n' "$key" |
      "${SSH[@]}" "umask 077 && mkdir -p $BASE/app && cd $BASE/app && touch .env.local && chmod 600 .env.local &&
        sed -i '/^DEEPSEEK_API_KEY=/d' .env.local && cat >> .env.local && echo wrote the hosted-model key to $BASE/app/.env.local" ;;
  setup)
    # The install runs detached on the host and this command follows its log. If the connection drops, or the
    # caller gives up waiting, the install goes on: running the command again picks the log up where it is.
    "${SSH[@]}" "mkdir -p $BASE/logs && cd $BASE/app || exit 1
      pid=\$(cat $BASE/logs/setup.pid 2>/dev/null)
      if [ -n \"\$pid\" ] && kill -0 \"\$pid\" 2>/dev/null; then
        echo 'An install is already running on the host. Following its log.'
      else
        LIVE_BASE=$BASE ${HF_ENDPOINT:+HF_ENDPOINT=$HF_ENDPOINT} nohup bash deploy/setup_gpu.sh > $BASE/logs/setup.log 2>&1 < /dev/null &
        pid=\$!
        echo \$pid > $BASE/logs/setup.pid
      fi
      tail -n +1 --pid=\$pid -f $BASE/logs/setup.log
      if grep -q '^== done' $BASE/logs/setup.log; then echo 'SETUP FINISHED'; else echo 'SETUP DID NOT FINISH: the last lines above say where it stopped'; exit 1; fi" ;;
  start | stop | restart | status | wait) "${SSH[@]}" "cd $BASE/app && LIVE_BASE=$BASE bash deploy/services.sh $*" ;;
  logs)
    # Returns by default, so that a script or an agent can read a log without hanging on it.
    service=${2:?service: llm, asr, tts, gateway or setup}
    case ${3:-60} in
      -f) "${SSH[@]}" "tail -n 80 -f $BASE/logs/$service.log" ;;
      *[!0-9]*) echo "usage: deploy/gpu.sh logs <service> [lines|-f]"; exit 2 ;;
      *) "${SSH[@]}" "tail -n ${3:-60} $BASE/logs/$service.log" ;;
    esac ;;
  tunnel)
    echo "Gateway available at http://127.0.0.1:${LIVE_LOCAL_PORT:-18770}/ while this command runs."
    exec ssh -p "$PORT" -N -o ServerAliveInterval=30 -L "${LIVE_LOCAL_PORT:-18770}:127.0.0.1:18770" "$LIVE_GPU_HOST" ;;
  open)
    link=$("${SSH[@]}" "sed -nE 's/.*url=([^\"]+)\".*/\1/p' $BASE/app/data/live-gateway/open.html" 2>/dev/null)
    [ -n "$link" ] || { echo "gateway is not running"; exit 1; }
    echo "With 'deploy/gpu.sh tunnel' running, open this one-time link in Chrome or Edge:"; echo "  $link" ;;
  token) "${SSH[@]}" "cat $BASE/app/data/live-gateway/token.txt" 2>/dev/null ;;
  phone)
    # A public port of the host serves the web page over HTTPS to holders of an access code (server/live_public.py).
    # LIVE_PUBLIC_PORT is the port to listen on. LIVE_PUBLIC_URL is the address that reaches it from outside; on
    # hosts that publish a port mapping in their environment it is worked out there.
    port=${LIVE_PUBLIC_PORT:-10100}
    mode=${2:-on}
    "${SSH[@]}" "set -e; cd $BASE/app; touch .env.local; chmod 600 .env.local
      sed -i '/^LIVE_PUBLIC_PORT=/d; /^LIVE_PUBLIC_URL=/d' .env.local
      if [ '$mode' = on ]; then
        url='${LIVE_PUBLIC_URL:-}'
        mapped=\$(printenv VAST_TCP_PORT_$port || true)
        [ -n \"\$url\" ] || { [ -n \"\${PUBLIC_IPADDR:-}\" ] && [ -n \"\$mapped\" ] && url=https://\$PUBLIC_IPADDR:\$mapped; }
        [ -n \"\$url\" ] || { echo 'set LIVE_PUBLIC_URL=https://host:port (the address that reaches port $port from outside)'; exit 1; }
        printf 'LIVE_PUBLIC_PORT=%s\nLIVE_PUBLIC_URL=%s\n' $port \"\$url\" >> .env.local
      fi
      LIVE_BASE=$BASE bash deploy/services.sh restart gateway >/dev/null"
    if [ "$mode" != on ]; then echo "The HTTPS entrance is closed."; exit 0; fi
    link=$("${SSH[@]}" "cd $BASE/app && export LIVE_DATA=$BASE/app/data
      for attempt in \$(seq 60); do curl -sk -m 2 -o /dev/null https://127.0.0.1:$port/ && break; sleep 1; done
      $BASE/venv/bin/python -m server.live_public" 2>/dev/null | tail -1)
    case $link in https://*) ;; *) echo "the entrance did not come up; see deploy/gpu.sh logs gateway"; exit 1 ;; esac
    echo "Open this on the phone (the link contains the access code, treat it like a password):"
    echo "  $link"
    echo "The certificate is private to this server, so the browser warns once: choose to continue."
    echo "iPhone and iPad must also trust it before voice works: ${link%%/#*}/ca.crt, then follow the page's steps."
    if [ -x "$ROOT/.venv/bin/segno" ]; then
      mkdir -p "$ROOT/data" && "$ROOT/.venv/bin/segno" --scale 8 --border 3 --output "$ROOT/data/phone-link.png" "$link" &&
        echo "QR code for the phone camera: $ROOT/data/phone-link.png"
    fi ;;
  run) shift; "${SSH[@]}" "cd $BASE/app && export LIVE_MODELS=$BASE/models LIVE_DATA=$BASE/app/data && $*" ;;
  *) sed -n '2,19p' "$0"; exit 2 ;;
esac
