#!/usr/bin/env bash
# Mount the shared project directory from the dataset host (master) over sshfs
# at the SAME absolute path on this worker, e.g.:
#   MASTER_HOST=10.42.0.1 MASTER_USER=jathnielj MASTER_PROJECT=/home/jathnielj/nidar_project \
#       ./scripts/mount_master.sh
# Key-based SSH auth only (BatchMode); no password is stored in scripts or env.
# The pipeline relies on identical paths on both ranks (shared datasets/ and runs/).
set -euo pipefail

MASTER_HOST="${MASTER_HOST:?set MASTER_HOST to the dataset host IP}"
MASTER_USER="${MASTER_USER:-$USER}"
MASTER_PROJECT="${MASTER_PROJECT:-/home/${MASTER_USER}/nidar_project}"
LOCAL_MNT="${LOCAL_MNT:-$HOME/Documents/NIDAR/Model Training}"

mkdir -p "$LOCAL_MNT"
if mountpoint -q "$LOCAL_MNT" 2>/dev/null; then
    if timeout 5 ls "$LOCAL_MNT" >/dev/null 2>&1; then
        echo "already mounted: $LOCAL_MNT"
        exit 0
    fi
    fusermount -u "$LOCAL_MNT" 2>/dev/null || true
fi

exec sshfs -f \
    -o BatchMode=yes,StrictHostKeyChecking=no,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
    "${MASTER_USER}@${MASTER_HOST}:${MASTER_PROJECT}" "$LOCAL_MNT"
