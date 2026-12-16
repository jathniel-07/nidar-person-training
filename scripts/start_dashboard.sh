#!/usr/bin/env bash
# Start the live training dashboard (master/dataset host only).
# Example:
#   CLUSTER_NODES="192.168.1.10:master,192.168.1.11:worker1,192.168.2.12:worker2" \
#   CLUSTER_SSH_USER=youruser CLUSTER_SSH_PASSWORD='...' \
#   ./scripts/start_dashboard.sh 8766
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${1:-8766}"
export TRAINING_LOG_FILE="${TRAINING_LOG_FILE:-$PWD/output/training.log}"
export CLUSTER_NODES="${CLUSTER_NODES:-192.168.1.10:master,192.168.1.11:worker1}"
export CLUSTER_SSH_USER="${CLUSTER_SSH_USER:-$USER}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
exec "$PYTHON_BIN" -u training_dashboard.py --host 127.0.0.1 --port "$PORT"
