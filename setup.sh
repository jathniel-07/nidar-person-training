#!/usr/bin/env bash
# NIDAR training — one-command setup for every node type.
#
#   ./setup.sh --role host     # dataset host: dashboard + guardian + validator
#   ./setup.sh --role worker   # GPU worker: launch scripts + GPU agent (+ optional sshfs mount)
#   ./setup.sh --role all --dry-run
#
# Idempotent: existing venv/.env are reused, nothing is overwritten blindly.
# Heavy steps (pip install, weights download, apt, systemd, mounts) are
# skipped with --skip-pip / printed only with --dry-run.
set -euo pipefail

ROLE="host"
DRY_RUN=0
SKIP_PIP=0
WITH_SYSTEMD=0
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$HOME/NIDAR}"
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

usage() {
  echo "Usage: $0 [--role host|worker|all] [--with-systemd] [--skip-pip] [--dry-run]"
  echo "Env:   PYTHON_BIN, VENV_DIR, MASTER_HOST, MASTER_USER, MASTER_PROJECT, LOCAL_MNT"
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --role) ROLE="$2"; shift 2 ;;
    --with-systemd) WITH_SYSTEMD=1; shift ;;
    --skip-pip) SKIP_PIP=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg: $1" >&2; usage 2 ;;
  esac
done

run() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "[dry-run] $*"
  else
    echo "+ $*"
    "$@"
  fi
}

section() { echo; echo "== $1 =="; }

echo "NIDAR setup — role=$ROLE dry_run=$DRY_RUN venv=$VENV_DIR"

section "Preflight"
for cmd in git "$PYTHON_BIN" ssh scp rsync; do
  if [ "$DRY_RUN" = 1 ] || command -v "$cmd" >/dev/null 2>&1; then
    echo "ok: $cmd"
  else
    echo "WARN: $cmd not found (install it, e.g. sudo apt install -y git python3 python3-venv sshfs rsync)"
  fi
done
PYVER=$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "?")
echo "python: $PYVER (reference: 3.14; >=3.10 required)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -2
else
  echo "WARN: nvidia-smi not found — GPU driver missing (workers need it; host GPU is optional)"
fi

section "Virtualenv ($VENV_DIR)"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  run "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
VPY="$VENV_DIR/bin/python"
run "$VPY" -m pip install --upgrade pip

section "Dependencies"
if [ "$SKIP_PIP" = 1 ]; then
  echo "skipped (--skip-pip)"
else
  run "$VPY" -m pip install -r "$ROOT_DIR/requirements.txt"
fi

section "Pretrained weights"
if [ "$SKIP_PIP" = 1 ]; then
  echo "skipped (--skip-pip)"
else
  run "$VPY" -c "from ultralytics import YOLO; YOLO('yolo11x.pt'); YOLO('yolo11n.pt')"
fi

section "Project directories & config"
for d in datasets runs_person output guardian person_models; do
  if [ "$DRY_RUN" = 1 ]; then echo "[dry-run] mkdir -p $ROOT_DIR/$d"; else mkdir -p "$ROOT_DIR/$d"; fi
done
if [ ! -f "$ROOT_DIR/.env" ]; then
  if [ "$DRY_RUN" = 1 ]; then echo "[dry-run] cp .env.example .env"; else cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"; echo "created .env from .env.example — edit it (ROBOFLOW_API_KEY etc.)"; fi
else
  echo ".env already exists — leaving untouched"
fi
chmod +x "$ROOT_DIR"/scripts/*.sh 2>/dev/null || true

if [ "$ROLE" = worker ] || [ "$ROLE" = all ]; then
  section "Worker: agent + launch helpers"
  cat > "$HOME/nidar_agent.sh" <<EOS
#!/bin/sh
exec "$VPY" "$ROOT_DIR/gpu_agent.py" --host 0.0.0.0 --port 8767
EOS
  chmod +x "$HOME/nidar_agent.sh"
  echo "wrote ~/nidar_agent.sh (dashboard GPU agent on :8767)"
  if [ -n "${MASTER_HOST:-}" ]; then
    LOCAL_MNT="${LOCAL_MNT:-$HOME/nidar-person-training}"
    echo "mounting $MASTER_HOST project at $LOCAL_MNT (same-path sshfs)..."
    run setsid -f env MASTER_HOST="$MASTER_HOST" MASTER_USER="${MASTER_USER:-$USER}" \
      MASTER_PROJECT="${MASTER_PROJECT:-/home/${MASTER_USER:-$USER}/nidar_training}" \
      LOCAL_MNT="$LOCAL_MNT" "$ROOT_DIR/scripts/mount_master.sh" </dev/null >/dev/null 2>&1
  else
    echo "MASTER_HOST unset — mount later with: MASTER_HOST=<host-ip> ./scripts/mount_master.sh"
  fi
  if [ "$WITH_SYSTEMD" = 1 ]; then
    echo "installing systemd units (nidar-cluster, nidar-mount) — edit IPs/IFACE in the units first (see README)"
    run sudo cp "$ROOT_DIR"/scripts/systemd/nidar-*.service /etc/systemd/system/
    run sudo systemctl daemon-reload
    run sudo systemctl enable nidar-cluster.service nidar-mount.service
  fi
fi

if [ "$ROLE" = host ] || [ "$ROLE" = all ]; then
  section "Host: dashboard + guardian + validator units"
  mkdir -p "$HOME/.config/systemd/user" "$HOME/.config/nidar-guardian"
  cat > "$HOME/.config/systemd/user/nidar-guardian.service" <<EOS
[Unit]
Description=NIDAR local-AI training guardian (24x7 monitor + auto-debug)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=$VPY "$ROOT_DIR/guardian/local_ai_guardian.py"
Restart=always
RestartSec=10
WorkingDirectory=$ROOT_DIR/guardian

[Install]
WantedBy=default.target
EOS
  cat > "$HOME/.config/systemd/user/nidar-master-validator.service" <<EOS
[Unit]
Description=NIDAR master-node validation + overfit guard
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=$VPY "$ROOT_DIR/guardian/master_validator.py"
Restart=always
RestartSec=10
WorkingDirectory=$ROOT_DIR/guardian

[Install]
WantedBy=default.target
EOS
  if [ ! -f "$HOME/.config/nidar-guardian/guardian.env" ]; then
    cat > "$HOME/.config/nidar-guardian/guardian.env" <<'EOF'
# Guardian config (master-local only, mode 600). Fill in worker IPs/password.
PROJECT_DIR=/home/USER/nidar-person-training
WORKER1=192.168.1.11
WORKER2=192.168.2.12
SSH_USER=USER
SSH_PASSWORD=
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
DASHBOARD_URL=http://127.0.0.1:8766
CLUSTER_NODES=192.168.1.10:master,192.168.1.11:worker1,192.168.2.12:worker2
CHECK_INTERVAL_S=60
EOF
    chmod 600 "$HOME/.config/nidar-guardian/guardian.env"
    echo "wrote ~/.config/nidar-guardian/guardian.env — EDIT IT (IPs/user/password)"
  fi
  run systemctl --user daemon-reload
  run systemctl --user enable nidar-guardian.service nidar-master-validator.service
  echo "tip: loginctl enable-linger $USER  (lets user services run 24x7 headless)"
fi

section "Done — next commands"
if [ "$ROLE" = worker ] || [ "$ROLE" = all ]; then
  cat <<'EOS'
# worker1 (rank 0 first):
RANK=0 MASTER_ADDR=<worker1-interconnect-ip> NCCL_SOCKET_IFNAME=<iface> \
  ./scripts/launch_rank.sh
# worker2 (rank 1, a few seconds later):
RANK=1 MASTER_ADDR=<worker1-interconnect-ip> NCCL_SOCKET_IFNAME=<iface> \
  ./scripts/launch_rank.sh
# GPU agent (for the dashboard cluster panel):
setsid -f ~/nidar_agent.sh
EOS
fi
if [ "$ROLE" = host ] || [ "$ROLE" = all ]; then
  cat <<'EOS'
# dashboard:
CLUSTER_NODES="<host>:master,<w1>:worker1,<w2>:worker2" ./scripts/start_dashboard.sh 8766
# guardian + validator (systemd):
systemctl --user start nidar-guardian.service nidar-master-validator.service
EOS
fi
echo
echo "Full walkthrough: README.md + docs/PIPELINE_AND_SETUP.md · Incidents: docs/ERROR_LOG.md"
