#!/usr/bin/env bash
# Publish the local GPU training dashboard through a Cloudflare Quick Tunnel,
# behind the password proxy in cloudflare_proxy.py.
#
#   dashboard (training_dashboard.py, 127.0.0.1:8766 by default)
#     -> password proxy (127.0.0.1:8768, cloudflare_proxy.py)
#     -> cloudflared Quick Tunnel -> https://<random>.trycloudflare.com
#
# Quick Tunnel URLs are random and change on every restart. No Cloudflare
# account/domain needed. For a permanent URL, use a Named Tunnel instead
# (requires a Cloudflare account + a domain on Cloudflare).
#
# Password: $DASHBOARD_PASSWORD if set, else generated once and stored in
#   ~/.local/share/gpu-dashboard-cf/password.txt  (mode 600)
# Any username works in the browser prompt; the password is the gate.
#
# Usage: ./run_cloudflare_dashboard.sh [dashboard_port]   # default 8766
set -euo pipefail

UPSTREAM_PORT="${1:-8766}"
PROXY_PORT="${PROXY_PORT:-8768}"
DIR="$(cd "$(dirname "$0")" && pwd)"
CLOUDFLARED="${CLOUDFLARED:-$HOME/.local/bin/cloudflared}"
LOG_DIR="${LOG_DIR:-/tmp/opencode}"
mkdir -p "$LOG_DIR"

# Download cloudflared if missing (x86_64 Linux binary).
if [ ! -x "$CLOUDFLARED" ]; then
  echo "[cf] cloudflared not found at $CLOUDFLARED, downloading..."
  mkdir -p "$(dirname "$CLOUDFLARED")"
  curl -fsSL -o "$CLOUDFLARED" \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
  chmod +x "$CLOUDFLARED"
fi

# Restart proxy + tunnel (leaves the dashboard itself untouched).
pkill -f "cloudflare_proxy.py" 2>/dev/null || true
pkill -f "cloudflared tunnel --url http://127.0.0.1:$PROXY_PORT" 2>/dev/null || true
sleep 1

nohup python3 "$DIR/cloudflare_proxy.py" --port "$PROXY_PORT" --upstream-port "$UPSTREAM_PORT" \
  > "$LOG_DIR/cf-proxy.log" 2>&1 &
echo "[cf] password proxy on 127.0.0.1:$PROXY_PORT (log: $LOG_DIR/cf-proxy.log)"

# http2 (not quic): single QUIC connection gave intermittent 530s on this network.
# --edge-ip-version 4: IPv6 RA route on this WiFi flaps, stranding the tunnel.
nohup "$CLOUDFLARED" tunnel --url "http://127.0.0.1:$PROXY_PORT" --protocol http2 --edge-ip-version 4 --no-autoupdate \
  > "$LOG_DIR/cloudflared.log" 2>&1 &
echo "[cf] cloudflared starting, waiting for public URL..."

URL=""
for _ in $(seq 1 30); do
  sleep 1
  URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG_DIR/cloudflared.log" | head -1 || true)
  [ -n "$URL" ] && break
done
if [ -z "$URL" ]; then
  echo "[cf] ERROR: no URL after 30s; see $LOG_DIR/cloudflared.log" >&2
  exit 1
fi

echo
echo "  Dashboard URL : $URL"
echo "  Username      : anything (e.g. your name)"
echo "  Password      : $(cat "$HOME/.local/share/gpu-dashboard-cf/password.txt" 2>/dev/null || echo '(set DASHBOARD_PASSWORD)')"
echo "  Password file : ~/.local/share/gpu-dashboard-cf/password.txt"
echo
echo "  Direct local dashboard (unchanged): http://127.0.0.1:$UPSTREAM_PORT"
echo "  Preferred: systemd units gpu-dashboard-{proxy,tunnel,watchdog} (auto-restart)."
echo "  Manual stop: systemctl --user stop gpu-dashboard-tunnel gpu-dashboard-proxy"
