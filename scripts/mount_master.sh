#!/usr/bin/env bash
# Mount the shared project directory from the dataset host (master) over sshfs
# at the SAME absolute path on this worker, e.g.:
#   MASTER_HOST=192.168.1.10 MASTER_USER=youruser PROJECT_DIR="$HOME/nidar-person-training" ./scripts/mount_master.sh
# The pipeline relies on identical paths on both ranks (shared datasets/ and runs/).
set -euo pipefail

MASTER_HOST="${MASTER_HOST:?set MASTER_HOST to the dataset host IP}"
MASTER_USER="${MASTER_USER:-$USER}"
MASTER_PROJECT="${MASTER_PROJECT:-/home/${MASTER_USER}/nidar_training}"
LOCAL_MNT="${LOCAL_MNT:-$HOME/nidar-person-training}"

mkdir -p "$LOCAL_MNT"
if mountpoint -q "$LOCAL_MNT" 2>/dev/null; then
    if timeout 5 ls "$LOCAL_MNT" >/dev/null 2>&1; then
        echo "already mounted: $LOCAL_MNT"
        exit 0
    fi
    fusermount -u "$LOCAL_MNT" 2>/dev/null || true
fi

# Password auth (lab convenience) or key auth (recommended: omit SSHPASS, use ssh-copy-id):
if [ -n "${MASTER_PASSWORD:-}" ]; then
    exec sshpass -p "$MASTER_PASSWORD" sshfs -f \
        -o StrictHostKeyChecking=no,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
        "${MASTER_USER}@${MASTER_HOST}:${MASTER_PROJECT}" "$LOCAL_MNT"
else
    exec sshfs -f \
        -o StrictHostKeyChecking=no,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
        "${MASTER_USER}@${MASTER_HOST}:${MASTER_PROJECT}" "$LOCAL_MNT"
fi
