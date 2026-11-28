#!/usr/bin/env bash
# Install SearXNG (AGPL-3.0) from source into ~/searxng, for AI Desk's own web searches only.
# It listens on 127.0.0.1:8090 with the JSON API on, the image proxy off (it never relays content
# for anyone) and the public-instance limiter off (no Redis needed). start-services.sh runs it.
set -euo pipefail

HOME_DIR="$HOME/searxng"
SRC="$HOME_DIR/src"
VENV="$HOME_DIR/venv"
SETTINGS="$HOME_DIR/settings.yml"
mkdir -p "$HOME_DIR"

if [ ! -d "$SRC/.git" ]; then
  echo "== cloning SearXNG"
  git clone --depth 1 https://github.com/searxng/searxng.git "$SRC"
else
  echo "== updating SearXNG"
  git -C "$SRC" pull --ff-only -q
fi

echo "== installing into $VENV"
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
uv pip install -q --python "$VENV/bin/python" -U pip setuptools wheel pyyaml msgspec typing-extensions
(cd "$SRC" && uv pip install -q --python "$VENV/bin/python" --no-build-isolation -e .)

if [ ! -s "$SETTINGS" ]; then
  echo "== writing $SETTINGS (new random secret key)"
  umask 077
  SECRET="$(openssl rand -hex 32)"
  cat > "$SETTINGS" <<EOF
# SearXNG for AI Desk: local use only. Overrides on top of SearXNG's default settings.
use_default_settings: true
general:
  instance_name: "aidesk-search"
  enable_metrics: false
server:
  bind_address: "127.0.0.1"
  port: 8090
  secret_key: "${SECRET}"
  limiter: false
  public_instance: false
  image_proxy: false
search:
  safe_search: 1
  formats:
    - html
    - json
outgoing:
  request_timeout: 5.0
EOF
fi

echo "== smoke test"
( cd "$SRC" && SEARXNG_SETTINGS_PATH="$SETTINGS" timeout 25 "$VENV/bin/python" -m searx.webapp >/tmp/searxng-smoke.log 2>&1 & )
for _ in $(seq 20); do
  curl -fsS "http://127.0.0.1:8090/healthz" >/dev/null 2>&1 && break
  sleep 1
done
if curl -fsS "http://127.0.0.1:8090/search?q=kubernetes&format=json" -o /tmp/searxng-smoke.json; then
  "$VENV/bin/python" -c "import json; d=json.load(open('/tmp/searxng-smoke.json')); print('results:', len(d.get('results', [])))"
else
  echo "smoke test failed; see /tmp/searxng-smoke.log"; tail -20 /tmp/searxng-smoke.log
fi
pkill -f "searx.webapp" 2>/dev/null || true
echo "Installed. start-services.sh runs it on 127.0.0.1:8090 and sets AIDESK_SEARCH=searxng (ddgs is the fallback)."
