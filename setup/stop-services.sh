#!/usr/bin/env bash
# Stop the AI Desk services started by start-services.sh.
#   ./setup/stop-services.sh          the app (api, mcp, a2a); Phoenix and SearXNG keep running
#   ./setup/stop-services.sh --all    also Phoenix and SearXNG
tmux kill-session -t =aidesk 2>/dev/null && echo "app stopped" || echo "app not running"
if [ "${1:-}" = "--all" ]; then
  tmux kill-session -t =aidesk-tools 2>/dev/null && echo "tools stopped" || echo "tools not running"
fi
