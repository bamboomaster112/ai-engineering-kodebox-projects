#!/usr/bin/env bash
# Start the AI Desk services in tmux, all bound to 127.0.0.1. Run again after the server restarts.
#   session "aidesk":       api 8000 (web app + UI), mcp 8001 (/mcp, Streamable HTTP), a2a 8002 (A2A agent)
#   session "aidesk-tools": phoenix 6006 (traces), searxng 8090 (web search), when installed
# Ollama runs as a systemd service (setup/install-ollama.sh). Choose a profile with AIDESK_PROFILE.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
BIN="$REPO/.venv/bin/aidesk"
[ -x "$BIN" ] || { echo "Run ./setup/bootstrap.sh first"; exit 1; }

up() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_port() { for _ in $(seq 1 "${2:-40}"); do up "$1" && return 0; sleep 0.5; done; return 1; }

# ---- tools: started once and left running, so traces survive app restarts --------------------
PHOENIX="$HOME/phoenix/venv/bin/phoenix"
SEARXNG_PY="$HOME/searxng/venv/bin/python"
if ! tmux has-session -t =aidesk-tools 2>/dev/null; then
  if [ -x "$PHOENIX" ] || [ -x "$SEARXNG_PY" ]; then tmux new-session -d -s aidesk-tools -n shell; fi
  if [ -x "$PHOENIX" ]; then
    tmux new-window -t =aidesk-tools: -n phoenix "env PHOENIX_HOST=127.0.0.1 PHOENIX_PORT=6006 \
      PHOENIX_GRPC_PORT=4317 PHOENIX_HOST_ROOT_PATH=/phoenix \
      PHOENIX_WORKING_DIR=$HOME/phoenix/data \
      PHOENIX_DEFAULT_RETENTION_POLICY_DAYS=${PHOENIX_RETENTION_DAYS:-14} \
      $PHOENIX serve 2>&1 | tee -a $HOME/phoenix/phoenix.log"
  fi
  if [ -x "$SEARXNG_PY" ]; then
    tmux new-window -t =aidesk-tools: -n searxng "cd $HOME/searxng/src && \
      env SEARXNG_SETTINGS_PATH=$HOME/searxng/settings.yml $SEARXNG_PY -m searx.webapp 2>&1 | tee -a $HOME/searxng/searxng.log"
  fi
fi
[ -x "$PHOENIX" ] && { wait_port 6006 80 && echo "phoenix 6006: up" || echo "phoenix 6006: not up (see ~/phoenix/phoenix.log)"; }
[ -x "$SEARXNG_PY" ] && { wait_port 8090 40 && echo "searxng 8090: up" || echo "searxng 8090: not up (see ~/searxng/searxng.log)"; }

# ---- app settings passed into tmux (tmux sessions don't inherit this shell's variables) -------
APP_ENV="AIDESK_DAILY_TOKEN_CAP=${AIDESK_DAILY_TOKEN_CAP:-150000} AIDESK_RUN_TOKEN_CAP=${AIDESK_RUN_TOKEN_CAP:-40000}"
[ -n "${AIDESK_PROFILE:-}" ] && APP_ENV="$APP_ENV AIDESK_PROFILE=$AIDESK_PROFILE"
[ -n "${AIDESK_DATA_DIR:-}" ] && APP_ENV="$APP_ENV AIDESK_DATA_DIR=$AIDESK_DATA_DIR"
if up 6006; then APP_ENV="$APP_ENV OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006"; fi
if up 8090; then APP_ENV="$APP_ENV AIDESK_SEARCH=${AIDESK_SEARCH:-searxng}"
elif [ -n "${AIDESK_SEARCH:-}" ]; then APP_ENV="$APP_ENV AIDESK_SEARCH=$AIDESK_SEARCH"; fi
if up 11434; then echo "ollama 11434: up"; else echo "ollama 11434: not up (keyword search only; sudo systemctl start ollama)"; fi
CAPS="$APP_ENV"
# Index first (before stopping anything), so a failure here never leaves you with no services.
env $CAPS "$BIN" ingest | grep -E '"(documents|chunks|dense|dense_note)"' | tr -d ' \n' && echo \
  || echo "warning: indexing failed; the previous index is kept"
tmux kill-session -t =aidesk 2>/dev/null || true
tmux new-session -d -s aidesk -n api "env $CAPS AIDESK_A2A_URL=http://127.0.0.1:8002 $BIN serve --port 8000 2>&1 | tee -a $REPO/var/api.log"
tmux new-window -t =aidesk: -n mcp "env $CAPS $BIN mcp --http --port 8001 2>&1 | tee -a $REPO/var/mcp.log"
tmux new-window -t =aidesk: -n a2a "env $CAPS $BIN a2a --port 8002 2>&1 | tee -a $REPO/var/a2a.log"

for port in 8000 8001 8002; do
  wait_port "$port" 40 && echo "port $port: up" || echo "port $port: NOT up"
done
curl -fsS http://127.0.0.1:8000/api/health >/dev/null && echo "api health: ok"
curl -fsS http://127.0.0.1:8002/.well-known/agent-card.json >/dev/null && echo "a2a agent card: ok"
"$BIN" models | sed -n '2,3p'
echo "Attach with: tmux attach -t aidesk   (detach: Ctrl-b d)"
