"""Temporary 3-rank DDP/KD smoke harness. Not part of production."""
import json
import os
import sys
import time
from pathlib import Path

sys.argv = ["worker_launch.py", "--yes", "--trust-teacher"]

import cluster_launch  # noqa: E402
cluster_launch._apply_ddp_no_sync_patch()

import worker_launch as _wl  # noqa: E402,F401  (installs production trainer/loader patches)
cluster_launch._apply_trainer_patches()
import advance_training as at  # noqa: E402

import torch  # noqa: E402

# Keep smoke sync reports out of production output/sync
_wl._SYNC_DIR = Path(at.BASE_DIR) / "output" / "smoke_sync"

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))

at.EPOCHS = 1
at.TEACHER_EPOCHS = 1
at.KD_TEACHER_CHUNK = 1
at.KD_EVERY_N_BATCHES = 1
at.STUDENT_WORKERS = 0
at.TEACHER_WORKERS = 0
at.DATASET_CACHE = "off"
at.ENABLE_OVERFIT_STOP = False
at.STUDENT_VAL_BATCH = 2
at.STUDENT_BATCH = 6  # global: 2/rank; 6-image ds -> 1 batch/rank/epoch

print(f"[smoke] start rank {RANK}/{WORLD} host={os.uname().nodename} BASE_DIR={at.BASE_DIR}", flush=True)
assert at.ENABLE_ONLINE_KD, "KD must be enabled for smoke"

base = Path(at.BASE_DIR)
ds_dir = base / "output" / "smoke_ds"
assert (ds_dir / "images" / "train").exists(), f"missing smoke dataset at {ds_dir}"
yaml_path = Path("/tmp") / f"smoke_data_rank{RANK}.yaml"
yaml_path.write_text(
    f"path: {ds_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
)

teacher_pt = Path(at.TEACHER_CKPT)
student_ckpt = Path(at.PROJECT_DIR) / "yolo11n_person_student_max_range" / "weights" / "best.pt"
assert teacher_pt.exists(), f"teacher missing: {teacher_pt}"
assert student_ckpt.exists(), f"student ckpt missing: {student_ckpt}"

from ultralytics import YOLO  # noqa: E402

student = YOLO(str(student_ckpt))
for ev, cb in at.build_online_kd_callbacks(teacher_pt).items():
    student.add_callback(ev, cb)

args = at.base_train_args(
    device=LOCAL_RANK, data=str(yaml_path), imgsz=at.DEPLOY_IMGSZ, epochs=1,
    batch=6, patience=1, lr0=at.STUDENT_LR0, close_mosaic=0,
    name="smoke_cluster_tmp", is_student=True, cache=False,
)
print(f"[smoke] training args: imgsz={args['imgsz']} rect={args['rect']} batch={args['batch']} "
      f"val={args.get('val')} workers={args['workers']} cache={args['cache']}", flush=True)
t0 = time.time()
at.safe_train(student.train, **args)
print(f"[smoke] TRAIN_OK rank {RANK} in {time.time()-t0:.1f}s", flush=True)

import torch.distributed as dist  # noqa: E402
assert dist.is_initialized() and dist.get_world_size() == WORLD, "process group not initialized"
dist.barrier()
best_pt = Path(student.trainer.best)
at._wait_shared_file(best_pt, timeout=120)
print(f"[smoke] best checkpoint visible: {best_pt} (size {best_pt.stat().st_size})", flush=True)

# Rank-0-only standalone validation with broadcast (safe_val)
m = YOLO(str(best_pt)) if (WORLD <= 1 or RANK == 0) else None
r = at.safe_val(
    m, 2, data=str(yaml_path), split="val",
    imgsz=int(max(at.DEPLOY_IMGSZ)), rect=True, verbose=False, workers=0,
    **at.precision_kwargs(torch.cuda.is_available()),
)
print(f"[smoke] SAFE_VAL_OK rank {RANK} map50={float(r.box.map50):.3f} map={float(r.box.map):.3f}", flush=True)
if m is not None:
    del m
torch.cuda.empty_cache()

# Rank-0-only export with broadcast + Pi/NCNN/ONNX checks
dist.barrier()
if RANK == 0:
    import shutil
    det_dir = base / "output" / "smoke_detector"
    if det_dir.exists():
        shutil.rmtree(det_dir)
at.DETECTOR_DIR = base / "output" / "smoke_detector"
# Flat layout for the smoke run (the real pipeline defaults to DETECTOR_RUN="run2").
at.DETECTOR_RUN = ""
at.export_detector(best_pt, str(yaml_path), {"smoke": True})
if RANK == 0:
    info = json.loads((at.DETECTOR_DIR / "deploy_info.json").read_text())
    assert info["onnx_check"]["ok"], info["onnx_check"]
    assert info["ncnn_check"]["ok"], info["ncnn_check"]
    assert info["pi_check"]["ok"], info["pi_check"]
    assert (at.DETECTOR_DIR / "pi_runtime_config.py").exists()
    print("[smoke] EXPORT_MULTI_RANK_OK files=" + ",".join(sorted(info["files"])), flush=True)
dist.barrier()

# Follower ranks must receive rank-0 export errors instead of hanging
err_propagated = False
try:
    at.export_detector(Path("/tmp/definitely_missing_smoke_checkpoint.pt"), str(yaml_path), {})
except RuntimeError as e:
    err_propagated = True
    print(f"[smoke] export error propagated on rank {RANK}: {str(e)[:120]}", flush=True)
assert err_propagated, "export_detector did not raise on missing checkpoint"
print(f"[smoke] EXPORT_ERROR_PROPAGATION_OK rank {RANK}", flush=True)
dist.barrier()
print(f"[smoke] ALL_OK rank {RANK}/{WORLD}", flush=True)
dist.destroy_process_group()
