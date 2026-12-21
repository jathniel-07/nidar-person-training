#!/usr/bin/env bash
# Launch one DDP rank of the training pipeline (3-node cluster defaults).
#   Rank 0 (master/dataset host): RANK=0 MASTER_ADDR=<rank0-ip> NCCL_SOCKET_IFNAME=<iface> ./scripts/launch_rank.sh
#   Rank 1/2 (workers):           RANK=1 MASTER_ADDR=<rank0-ip> NCCL_SOCKET_IFNAME=<iface> ./scripts/launch_rank.sh --trust-teacher
# Extra args are forwarded (e.g. --trust-teacher to reuse an existing teacher checkpoint).
# The worker sees the shared project directory over sshfs at the same path.
set -euo pipefail
cd "$(dirname "$0")/.."

export RANK="${RANK:-0}"
export WORLD_SIZE="${WORLD_SIZE:-3}"
export CLUSTER_WORLD_SIZE="${CLUSTER_WORLD_SIZE:-3}"
export LOCAL_RANK="${LOCAL_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:?set MASTER_ADDR to the rank-0 IP on the worker interconnect}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:?set NCCL_SOCKET_IFNAME to the interconnect interface, e.g. enp0s31f6}"
export STUDENT_BATCH_OVERRIDE="${STUDENT_BATCH_OVERRIDE:-16}"
export TEACHER_BATCH_OVERRIDE="${TEACHER_BATCH_OVERRIDE:-4}"
export TEACHER_IMGSZ_OVERRIDE="${TEACHER_IMGSZ_OVERRIDE:-1280}"
export KD_TEACHER_CHUNK_OVERRIDE="${KD_TEACHER_CHUNK_OVERRIDE:-1}"
export KD_EVERY_OVERRIDE="${KD_EVERY_OVERRIDE:-4}"
export DATASET_CACHE="${DATASET_CACHE:-off}"
export CLUSTER_ALL_RANK_VAL="${CLUSTER_ALL_RANK_VAL:-1}"
export CLUSTER_EPOCH_BARRIER="${CLUSTER_EPOCH_BARRIER:-1}"
export NCCL_TIMEOUT_S="${NCCL_TIMEOUT_S:-3600}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Set to 1 to skip the DDP no_sync patch (see docs/ERROR_LOG.md ERR-10 bisect)
export CLUSTER_DISABLE_NO_SYNC_PATCH="${CLUSTER_DISABLE_NO_SYNC_PATCH:-0}"

PYTHON_BIN="${PYTHON_BIN:-$HOME/NIDAR/bin/python}"
exec "$PYTHON_BIN" -u worker_launch.py --yes "$@"
