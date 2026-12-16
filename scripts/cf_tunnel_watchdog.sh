#!/usr/bin/env bash
# Watchdog for the Cloudflare Quick Tunnel: health-check the public URL
# (via 1.1.1.1-resolved IP, since this machine's ISP DNS doesn't resolve
# *.trycloudflare.com). Two consecutive failures -> restart the tunnel unit.
# Catches the "cloudflared alive but edge connection dead" failure mode that
# process supervision alone misses.
set -u

LOG="${CF_TUNNEL_LOG:-/tmp/opencode/cloudflared.log}"
UNIT="gpu-dashboard-tunnel.service"
STATE="${XDG_RUNTIME_DIR:-/tmp/opencode}/cf-watchdog-failures"
MAX_FAIL=2

URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" 2>/dev/null | tail -1 || true)
if [ -z "$URL" ]; then
  echo "[watchdog] no tunnel URL in $LOG yet; skipping"
  exit 0
fi
HOST=$(echo "$URL" | sed 's|https://||')
IP=$(dig +short @1.1.1.1 "$HOST" 2>/dev/null | head -1)
if [ -z "$IP" ]; then
  echo "[watchdog] could not resolve $HOST via 1.1.1.1; skipping"
  exit 0
fi

if curl -s -m 10 --resolve "$HOST:443:$IP" "$URL/__health" 2>/dev/null | grep -q '"ok": true'; then
  rm -f "$STATE"
  echo "[watchdog] OK $URL"
  exit 0
fi

FAILS=$(cat "$STATE" 2>/dev/null || echo 0)
FAILS=$((FAILS + 1))
echo "$FAILS" > "$STATE"
echo "[watchdog] health check failed ($FAILS/$MAX_FAIL) for $URL"
if [ "$FAILS" -ge "$MAX_FAIL" ]; then
  rm -f "$STATE"
  echo "[watchdog] restarting $UNIT"
  systemctl --user restart "$UNIT"
fi
