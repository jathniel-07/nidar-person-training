#!/usr/bin/env python3
"""Train the NIDAR student ON a Jetson Nano (4 GB unified RAM, 128-core Maxwell).

Design constraints this file encodes (see README.md in this folder for the why):
- Batch 2, square 640x640 input (rect profiles are a Pi 5 choice; 640² is the
  best FPS/accuracy point on Maxwell and avoids variable-shape autotune issues)
- Knowledge distillation OFF on-device: the 57M teacher does not fit alongside
  training on 4 GB. Use the pseudo-labelled distill dataset prepared on a
  workstation (teacher knowledge is already baked into its labels).
- AMP FP16 (Maxwell-friendly), cuDNN benchmark OFF, TF32 OFF (unsupported),
  channels_last OFF, validation loader in-process (workers=0 via wrapper),
  train dataloader workers=2 with persistent workers, cache off (streaming).
- Spawn multiprocessing start method (no forkserver handshake fragility).

Usage (on the Nano, JetPack + compatible torch/ultralytics installed):
  python3 train_nano.py --yes
  NANO_IMGSZ=512 NANO_BATCH=2 NANO_EPOCHS=100 python3 train_nano.py --yes
  python3 train_nano.py --print-config     # show resolved config, train nothing

Prerequisite data: datasets/distill/ must already exist (built on a workstation
by the main pipeline, then copied to the Nano). This script never builds it.
"""
import os
import sys
from pathlib import Path

# --- strip --nano-* flags before advance_training parses argv at import ---
NANO_FLAGS = {}
_clean_argv = [sys.argv[0]]
_i = 1
while _i < len(sys.argv):
    a = sys.argv[_i]
    if a.startswith("--nano-"):
        key = a[2:]
        if "=" in key:
            kk, vv = key.split("=", 1)
            NANO_FLAGS[kk] = vv
        elif _i + 1 < len(sys.argv) and not sys.argv[_i + 1].startswith("--"):
            NANO_FLAGS[key] = sys.argv[_i + 1]
            _i += 1
        else:
            NANO_FLAGS[key] = "1"
    else:
        _clean_argv.append(a)
    _i += 1
sys.argv = _clean_argv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATASET_CACHE", "off")

import multiprocessing as _mp

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import torch  # noqa: E402

# Maxwell realities: no TF32, no tensor cores; deterministic algo selection.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

import advance_training as at  # noqa: E402

# --- Nano configuration (env-overridable) ---
NANO_IMGSZ = int(NANO_FLAGS.get("nano-imgsz", os.environ.get("NANO_IMGSZ", "640")))
NANO_BATCH = int(NANO_FLAGS.get("nano-batch", os.environ.get("NANO_BATCH", "2")))
NANO_EPOCHS = int(NANO_FLAGS.get("nano-epochs", os.environ.get("NANO_EPOCHS", "100")))
NANO_WORKERS = int(NANO_FLAGS.get("nano-workers", os.environ.get("NANO_WORKERS", "2")))
NANO_RECT = NANO_FLAGS.get("nano-rect", os.environ.get("NANO_RECT", "0")) == "1"

at.STUDENT_BATCH = NANO_BATCH
at.STUDENT_WORKERS = NANO_WORKERS
at.TEACHER_WORKERS = 0
at.EPOCHS = NANO_EPOCHS
at.ENABLE_ONLINE_KD = False  # teacher does not fit alongside training in 4 GB
at.IMGSZ = (576, 1024) if NANO_RECT else (NANO_IMGSZ, NANO_IMGSZ)
at.DEPLOY_IMGSZ = at.IMGSZ

# channels_last off + val loader in-process (no worker spawn memory spike)
_orig_bta = at.base_train_args


def _nano_bta(*a, **k):
    d = _orig_bta(*a, **k)
    d["channels_last"] = False
    d["amp"] = True
    d["compile"] = False
    return d


at.base_train_args = _nano_bta

try:
    import ultralytics.data.build as _udb

    _orig_bd = _udb.build_dataloader

    def _bd_no_val_workers(*a, **kw):
        import inspect

        bound = inspect.signature(_orig_bd).bind_partial(*a, **kw)
        if not bound.arguments.get("shuffle", True):
            bound.arguments["workers"] = 0
        return _orig_bd(*bound.args, **bound.kwargs)

    _udb.build_dataloader = _bd_no_val_workers
    import ultralytics.models.yolo.detect.train as _dt

    _dt.build_dataloader = _bd_no_val_workers
except Exception as _e:  # noqa: BLE001
    print(f"[nano] val-workers patch failed: {_e}")

# Persistent train-loader workers (spawned once, reused every epoch)
try:
    _OrigIDL = _udb.InfiniteDataLoader

    class _PersistentIDL(_OrigIDL):
        def __init__(self, *a, **k):
            if k.get("num_workers", 0) and "persistent_workers" not in k:
                k["persistent_workers"] = True
            super().__init__(*a, **k)

    _udb.InfiniteDataLoader = _PersistentIDL
except Exception:
    pass


def _print_config():
    print("=== NIDAR Jetson Nano training config ===")
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    print(f"imgsz: {at.IMGSZ} (rect={NANO_RECT})  batch: {at.STUDENT_BATCH}  "
          f"epochs: {at.EPOCHS}  workers: {at.STUDENT_WORKERS}")
    print(f"KD: {'ON' if at.ENABLE_ONLINE_KD else 'OFF'} (distill labels carry teacher knowledge)")
    print(f"AMP: on (FP16)  benchmark: {torch.backends.cudnn.benchmark}  TF32: {torch.backends.cuda.matmul.allow_tf32}")
    print(f"channels_last: False  val workers: 0 (in-process)  cache: {at.DATASET_CACHE}")
    d = ROOT / "datasets" / "distill"
    print(f"distill dataset: {'present' if (d / 'data_distill.yaml').exists() else 'MISSING - build it on a workstation first (see README)'}")
    print(f"project root: {ROOT}")


if __name__ == "__main__":
    if "--print-config" in sys.argv:
        _print_config()
        raise SystemExit(0)
    _print_config()
    _d = ROOT / "datasets" / "distill" / "data_distill.yaml"
    if not _d.exists():
        print(f"[nano] ERROR: {_d} not found.\n"
              "Build the distill dataset on a workstation (main pipeline, stage 4), "
              "then rsync datasets/distill/ to this Nano. Teacher pseudo-labelling "
              "does not run on-device by design.")
        raise SystemExit(2)
    # Skip merge/teacher stages on-device: reuse the distill dataset as-is.
    _orig_once = at.build_distill_once

    def _reuse_distill(teacher, merged_yaml, device):
        print("[nano] reusing prebuilt distill dataset (on-device run)")
        return str(_d)

    at.build_distill_once = _reuse_distill
    at.main()
