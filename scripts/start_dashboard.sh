#!/usr/bin/env bash
# Start the live training dashboard (master/dataset host only).
#
# Authentication: key-based SSH (no passwords in env files or scripts). Each node
# entry may override its SSH user: ip:role:user (legacy ip:role still works).
# Example:
#   CLUSTER_NODES="10.42.0.1:master:jathnielj,10.42.0.2:worker1:jathnielj,10.42.1.50:worker2:arco" \
#   ./scripts/start_dashboard.sh 8766
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${1:-8766}"
export TRAINING_LOG_FILE="${TRAINING_LOG_FILE:-$PWD/output/training.log}"
export CLUSTER_NODES="${CLUSTER_NODES:-10.42.0.1:master:jathnielj,10.42.0.2:worker1:jathnielj,10.42.1.50:worker2:arco}"
export CLUSTER_SSH_USER="${CLUSTER_SSH_USER:-$USER}"

# Optional shared env file (password-free): CLUSTER_NODES, MASTER_ADDR, ...
if [ -f "$HOME/nidar_master_cfg/dashboard.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$HOME/nidar_master_cfg/dashboard.env"
    set +a
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
exec "$PYTHON_BIN" -u training_dashboard.py --host 0.0.0.0 --port "$PORT"
