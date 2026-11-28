#!/usr/bin/env bash
# Install Arize Phoenix (ELv2, source-available; fine for personal use) into its own virtual
# environment at ~/phoenix, so its dependencies never mix with AI Desk's.
# start-services.sh runs it on 127.0.0.1:6006 and points AI Desk's OpenTelemetry spans at it;
# the UI is published at /phoenix/ behind the same nginx login as /app/.
set -euo pipefail

HOME_DIR="$HOME/phoenix"
VENV="$HOME_DIR/venv"
mkdir -p "$HOME_DIR/data"
chmod 700 "$HOME_DIR"

[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
echo "== installing arize-phoenix (a few minutes)"
uv pip install -q --python "$VENV/bin/python" -U arize-phoenix
"$VENV/bin/python" -c "import phoenix; print('phoenix', phoenix.__version__)"
echo "Installed. start-services.sh runs it (traces kept ${PHOENIX_RETENTION_DAYS:-14} days)."
