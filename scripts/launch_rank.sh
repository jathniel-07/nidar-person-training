#!/usr/bin/env bash
# Launch one DDP rank of the training pipeline.
#   Rank 0 (dataset/GUI host peer):  RANK=0 MASTER_ADDR=<rank0-ip> NCCL_SOCKET_IFNAME=<iface> ./scripts/launch_rank.sh
#   Rank 1 (second worker):         RANK=1 MASTER_ADDR=<rank0-ip> NCCL_SOCKET_IFNAME=<iface> ./scripts/launch_rank.sh --trust-teacher
# Extra args are forwarded (e.g. --trust-teacher to reuse an existing teacher checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."

export RANK="${RANK:-0}"
export WORLD_SIZE="${WORLD_SIZE:-2}"
export LOCAL_RANK="${LOCAL_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:?set MASTER_ADDR to the rank-0 IP on the worker interconnect}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:?set NCCL_SOCKET_IFNAME to the interconnect interface, e.g. enp0s31f6}"
export TEACHER_BATCH_OVERRIDE="${TEACHER_BATCH_OVERRIDE:-4}"
export TEACHER_IMGSZ_OVERRIDE="${TEACHER_IMGSZ_OVERRIDE:-1280}"
export DATASET_CACHE="${DATASET_CACHE:-off}"
export STUDENT_BATCH_OVERRIDE="${STUDENT_BATCH_OVERRIDE:-32}"
export KD_TEACHER_CHUNK_OVERRIDE="${KD_TEACHER_CHUNK_OVERRIDE:-8}"
export NCCL_TIMEOUT_S="${NCCL_TIMEOUT_S:-3600}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Set to 1 to skip the DDP no_sync patch (see docs/ERROR_LOG.md ERR-10 bisect)
export CLUSTER_DISABLE_NO_SYNC_PATCH="${CLUSTER_DISABLE_NO_SYNC_PATCH:-0}"

PYTHON_BIN="${PYTHON_BIN:-$HOME/NIDAR/bin/python}"
exec "$PYTHON_BIN" -u worker_launch.py --yes "$@"
