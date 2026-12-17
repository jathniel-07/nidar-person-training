#!/usr/bin/env python3
"""Single-GPU student training fallback (see README + docs/ERROR_LOG.md ERR-10).

Runs the full pipeline on ONE GPU: no DDP collectives, so the epoch-end
desync cannot occur. Validation stays ON (best-checkpoint + overfit guard
work normally single-rank). Dataloader workers are 0 (in-process loading)
because forkserver spawns near dataloader creation are implicated in the
rank stalls/deaths. Reuses ~/nidar_local/distill if present.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATASET_CACHE", "off")

import advance_training as at

at.STUDENT_BATCH = 16
at.STUDENT_WORKERS = 0
at.TEACHER_WORKERS = 0

_local_yaml = Path.home() / "nidar_local" / "data_distill_local.yaml"
_local_dir = Path.home() / "nidar_local" / "distill"
if _local_yaml.exists() and (_local_dir / "train" / "images").exists():
    def _reuse_local(teacher, merged_yaml, device):
        print(f"[solo] reusing LOCAL distill copy via {_local_yaml}")
        return str(_local_yaml)

    at.build_distill_once = _reuse_local
    print("[solo] distill -> local NVMe copy (no rebuild)")
else:
    print("[solo] no local distill copy found - pipeline will build/reuse shared distill")

at.main()
