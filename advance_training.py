r"""
Person Detection + ReID Training Pipeline for Raspberry Pi 5 (drone, 0-45 m altitude, nadir/dead-down view)
=============================================================================================
Target Hardware : Raspberry Pi 5 (4x Cortex-A76 @ 2.4 GHz, 8 GB LPDDR4X, 64-bit OS)
Camera Input    : 1280 x 720 (16:9 native aspect ratio, nadir / 90 deg dead-down)
                  via Raspberry Pi Camera Module 3 - 12 MP, Sony IMX708, ~75 deg HFoV
Detector Model  :
  - TEACHER : YOLO11x (~56.9M params, within 50-90M constraint) -> Online Feature/Logit + Offline KD
  - STUDENT : YOLO11n custom P2(+P5) head (~3M params) -> Real-time edge inference on Pi 5 (NCNN)
ReID Model      : OSNet (osnet_x0_5 ~0.6M params) -> P=8, K=4 Triplet loss, ONNX + NCNN export

Training GPU    : RTX 5050 Laptop, 8 GB VRAM (all batch sizes below are tuned for this)

USAGE
    python advance_training.py --camera-mode nadir [--profile high_accuracy]
                                          [--hfov 70] [--keep-names a,b] [--yes] [--trust-teacher]
    --camera-mode  CHOICE: "nadir" = camera looks straight down (90 deg dead-down; enables vertical flip),
                   "oblique" = gimbal tilted / forward looking. Default (if omitted): "nadir".
    --hfov         horizontal field of view of YOUR camera lens in degrees (default 75 - Raspberry Pi
                    Camera Module 3 / Sony IMX708). Used for the 0-45 m range-feasibility report
                   (persons' pixel size at the network input).
    --keep-names   extra class names (comma separated) to treat as "person".
    --yes          do not stop for confirmation when a dataset has unrecognised class names.
    --trust-teacher  reuse an existing teacher checkpoint that has no dataset signature file.

NOTE (Ultralytics >= 8.4.80): the args `half=True` / `int8=True` were replaced by a single
`quantize` argument (16 = FP16, 8 = INT8, 32 = FP32). Every precision flag goes through
`precision_kwargs()`.

CHANGE LOG
----------
 Rev A / Rev B : see previous revisions (class-merge fix, versioned teacher, teacher-scale KD,
                 zoom-controlled SAHI, 0-45 m range report, Pi runtime config).
 Rev C (this file)  - "numpy uint8 / shape / memory errors + DataLoader worker deaths on Windows"
   [C1] DataLoader workers cut (student 4, teacher 2). Ultralytics doubles `workers` for the
        validation loader, so the old value of 8 spawned 16 processes on Windows, each with its own
        dataset copy and mosaic buffers -> RAM / page-file exhaustion ("worker exited unexpectedly",
        "Unable to allocate ... uint8").
   [C2] `cache` argument is now honoured (it was hard-coded to "disk"). choose_cache() always returns
        "disk" on Windows because a RAM cache is duplicated into every spawned worker.
   [C3] Label rows are normalised to 5 columns (class cx cy w h) when merging. Polygon rows (e.g. from
        segmentation exports) or 6-column rows are converted to boxes, so label files are never ragged
        (numpy "inhomogeneous shape" errors). Malformed rows are counted and skipped.
   [C4] Recall-breakdown matching no longer sorts every GT x prediction pair (huge in dense scenes);
        only pairs with IoU >= 0.5 are matched.
   [C5] Defensive label parsing in read_label_lines() (skips rows that are not numeric).
 Rev D (this file)  - "Raspberry Pi 5 + 0-45 m nadir dead-down deployment review"
    [D1]  Target hardware corrected: pipeline now documented/tuned for Raspberry Pi 5 (Cortex-A76,
         LPDDR4X) instead of Pi 4 / Cortex-A72; FP16-inference estimates re-based (+~2x) and profile
         key `pi4_fps` renamed to `pi5_fps`.
    [D2]  Deployment envelope corrected: detection range extended from 0-40 m to 0-45 m (moving drone).
    [D3]  Camera default corrected: `nadir` (90 deg dead-down) is now the default camera mode (the old
         default `oblique` silently dropped the vertical-flip augmentation for a camera pointing down).
    [D4]  Student training: MixUp disabled (was 0.10) - convex image/bbox mixing destroys tight small-
         person boxes and scale priors, the exact failure mode in 0-45 m drone footage.
    [D5]  Rect fine-tune + quick-val now run at the real deployed imgsz (DEPLOY_IMGSZ) instead of
         max(DEPLOY_IMGSZ) (square input) - the old checkpoint comparison was invalid.
    [D6]  SAHI patch generation no longer requires >= 2 persons per patch (single-person tiny scenes
         were left without any zoomed supervision.
    [D7]  Camera corrected to the Raspberry Pi Camera Module 3 (12 MP, Sony IMX708, ~75 deg HFoV); the
         default CAMERA_HFOV_DEG is now 75.
    [D8]  High-speed design envelope added: DRONE_SPEED_MPS = 15.0 and stronger MotionBlur augmentation
         (blur_limit 5->6, p 0.25->0.35) tuned for ~15 m/s drone flight.
  Rev E (this file)  - "Linux (Ubuntu) run + Roboflow hosted datasets"
    [E1] Script executed on LINUX as "advance_training.py" (weights resolved relative to the repo:
         TEACHER_WEIGHTS=<repo>/yolo11x.pt, STUDENT_WEIGHTS=<repo>/yolo11n.pt - no Windows paths).
    [E2] Roboflow Inference SDK added: InferenceHTTPClient -> configure(InferenceConfiguration) with the
         personal API key embedded; infer(image, model_id="mixed-dataset-aerial-person/2") runs the
         AerialPerson-Mix inference model automatically.
    [E3] visDrone v5 added to DATASETS (datasets-7vdpa/visdrone-zzrsu v5) -> auto-downloaded from
         Roboflow into DATA_DIR/raw/visdrone on run (Linux-friendly, no local A:\ paths).
    [E4] Roboflow dataset download falls back to the embedded personal API key (ROBOFLOW_INFERENCE_API_KEY).
    [E5] Teacher dataset signature bumped to v3 (visDrone v5 joined insan+sard in the merged set).
    [E6] Dataset loading pipeline now loads the dataset into RAM by default (DATASET_CACHE=ram via CLI
         --cache / env DATASET_CACHE; force 'disk' if the merged set does not fit in RAM).
    [E8] DDP multi-GPU support: device is taken from torchrun's LOCAL_RANK (per-rank GPU) + NCCL env.
"""

import os as _os
_os.environ.setdefault("YOLO_AUTOINSTALL", "false")
_os.environ.setdefault("YOLO_OFFLINE", "1")

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

# ====================================================================== ROBOFLOW INFERENCE (aerial person mix)
# Credentials come strictly from the environment - never hardcode an API key.
ROBOFLOW_INFERENCE_API_KEY = (
    os.environ.get("ROBOFLOW_INFERENCE_API_KEY") or os.environ.get("ROBOFLOW_API_KEY") or ""
)
ROBOFLOW_INFERENCE_CLIENT = None
INFERENCE_SDK_AVAILABLE = False
try:
    from inference_sdk import InferenceHTTPClient, InferenceConfiguration
except ImportError as _e:
    print(f"[Roboflow] inference-sdk unavailable ({_e}) - Roboflow inference disabled. pip install inference-sdk")
else:
    if not ROBOFLOW_INFERENCE_API_KEY:
        print("[Roboflow] no API key found - set ROBOFLOW_API_KEY (or ROBOFLOW_INFERENCE_API_KEY) to enable inference")
    else:
        ROBOFLOW_INFERENCE_CLIENT = InferenceHTTPClient(
            api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
            api_key=ROBOFLOW_INFERENCE_API_KEY,
        ).configure(InferenceConfiguration(
            api_key_transport="header",  # header-based auth (inference v1.5.0+)
        ))
        INFERENCE_SDK_AVAILABLE = True

ROBOFLOW_INFERENCE_MODEL_ID = "mixed-dataset-aerial-person/2"


def infer_aerial_person(image_path) -> dict:
    """Run the Roboflow 'mixed-dataset-aerial-person' inference model on an image."""
    if not INFERENCE_SDK_AVAILABLE or ROBOFLOW_INFERENCE_CLIENT is None:
        if not ROBOFLOW_INFERENCE_API_KEY:
            raise SystemExit("Roboflow inference needs an API key: export ROBOFLOW_API_KEY=<key> "
                             "(and pip install inference-sdk)")
        raise SystemExit("inference-sdk is required for Roboflow inference - run: pip install inference-sdk")
    return ROBOFLOW_INFERENCE_CLIENT.infer(str(image_path), model_id=ROBOFLOW_INFERENCE_MODEL_ID)


# ====================================================================== CLI  [B1]
def _parse_cli():
    ap = argparse.ArgumentParser(description="Person detection + ReID training for Raspberry Pi 5 (drone)")
    ap.add_argument("--camera-mode", choices=["oblique", "nadir"], default=None,
                    help="camera orientation: 'nadir' = 90 deg dead-down (default), 'oblique' = gimbal tilt")
    ap.add_argument("--profile", default=None, help="resolution profile name (see RESOLUTION_PROFILES)")
    ap.add_argument("--hfov", type=float, default=None, help="camera horizontal FOV in degrees (default 75 - Raspberry Pi Camera Module 3 / Sony IMX708)")
    ap.add_argument("--keep-names", default="", help="extra person class names, comma separated")
    ap.add_argument("--yes", action="store_true", help="do not prompt on unrecognised class names")
    ap.add_argument("--trust-teacher", action="store_true",
                    help="reuse an existing teacher checkpoint only when dataset_signature.json is missing")
    ap.add_argument("--cache", default=None, choices=["ram", "disk", "off"],
                    help="dataset image cache: 'ram' = load dataset images into RAM, 'disk' = file cache, "
                         "'off' = stream from disk. Default: DATASET_CACHE env var or 'ram'.")
    ap.add_argument("--failsafe", action="store_true",
                    help="failsafe: if a training run crashes, retry once automatically with cache='disk' and device='cpu'.")
    ap.add_argument("--no-kd", action="store_true",
                    help="ablation: disable online KD (no teacher feature/logit/DFL distillation).")
    ap.add_argument("--no-pseudo", action="store_true",
                    help="ablation: disable offline teacher pseudo-labelling (train on GT only).")
    ap.add_argument("--dry-run", action="store_true",
                    help="smoke-check only: validate class maps, merged splits, P2 forward/backward, KD hook "
                         "pairing and ONNX candidate counts, then exit without training.")
    args, _ = ap.parse_known_args()
    return args


_ARGS = _parse_cli()

# ====================================================================== SWITCHES
RUN_DETECTOR = True
RUN_REID = True

ENABLE_ONLINE_KD = not _ARGS.no_kd   # Online CWD Feature + Soft-Logit + DFL Distillation (--no-kd ablates)
ENABLE_PSEUDO_LABELS = not _ARGS.no_pseudo  # offline teacher pseudo-labels (--no-pseudo ablates)
DRY_RUN = bool(_ARGS.dry_run)       # smoke-check mode: validate wiring, then exit
ENABLE_SAHI_SLICING = True          # Generate zoomed high-SNR patches for tiny aerial persons
ENABLE_RECT_FINETUNE = True         # 20-epoch rect=True, mosaic=0.0 refinement after main training
USE_CUSTOM_P2_STUDENT = True        # Build a stride-4 P2 small-person student architecture
USE_P5_HEAD = True                  # keep a stride-32 head (large persons at 0-5 m altitude)
EVAL_TEACHER = True                 # Set False to skip the (slow, memory-hungry) 1280px teacher evaluation

# "oblique" = gimbal tilted (persons upright)  -> no vertical flip
# "nadir"   = camera looking straight down     -> vertical flip is a valid augmentation
CAMERA_MODE_EXPLICIT = (_ARGS.camera_mode is not None) or ("CAMERA_MODE" in os.environ)
CAMERA_MODE = _ARGS.camera_mode or os.environ.get("CAMERA_MODE", "nadir")
CAMERA_HFOV_DEG = _ARGS.hfov or float(os.environ.get("CAMERA_HFOV_DEG", 75.0))

ASSUME_YES = bool(_ARGS.yes)
ALLOW_UNSIGNED_TEACHER = bool(_ARGS.trust_teacher)
DATASET_CACHE = (_ARGS.cache or os.environ.get("DATASET_CACHE") or "ram").strip().lower()
if DATASET_CACHE not in ("ram", "disk", "off"):
    raise SystemExit(f"Unknown DATASET_CACHE '{DATASET_CACHE}'. Choose 'ram', 'disk' or 'off' (stream from disk).")
FAULT_TORABLE = bool(_ARGS.failsafe)

# ====================================================================== DATASETS
DATASETS = [
    dict(tag="insan", workspace="jathniel-j-urk26ae4013", project="memet-umut-emir-insan-5hlvz", version=1),
    dict(tag="sard",  workspace="datasets-pdabr",         project="sard-8xjhy",                  version=17),
    # Aerial person detection dataset (visDrone v5 via Roboflow Universe) -> auto-downloaded from the internet
    dict(tag="visdrone", workspace="datasets-7vdpa",       project="visdrone-zzrsu",              version=5),
]
# Only classes whose (lower-cased) name is in KEEP_NAMES are kept and mapped to class 0 "person".
KEEP_NAMES = {"person", "pedestrian", "people", "human", "insan"}
KEEP_NAMES |= {n.strip().lower() for n in _ARGS.keep_names.split(",") if n.strip()}
# Names we KNOW are not persons (dropped silently). Any other name triggers the confirmation [B3].
KNOWN_NON_PERSON = {
    "bicycle", "bike", "car", "van", "truck", "bus", "motor", "motorcycle", "motorbike", "tricycle",
    "awning-tricycle", "vehicle", "boat", "ship", "train", "ignored regions", "ignored-regions",
    "others", "other", "background", "dog", "cat", "animal", "horse", "traffic light", "building",
}
CONFIRM_CLASS_MAP = True
FORCE_REDOWNLOAD = False

# ---- LOCAL / MANUAL EXTRA DATASETS -----------------------------------------
# Roboflow-hosted sources (insan / sard / visdrone) above are auto-downloaded into
# DATA_DIR/raw/<tag> by download_all(). Local folder overrides (must contain data.yaml)
# can be listed here; Roboflow-hosted v5 now arrives automatically, so no local path is needed.
EXTRA_DATASETS = [p for p in os.environ.get("EXTRA_DATASETS", "").split(os.pathsep) if p.strip()]

# ====================================================================== RESOLUTION PROFILES
# FPS values are CONSERVATIVE estimates. ALWAYS benchmark on the target Pi 5 before trusting them.
# (Raspberry Pi 5 = Cortex-A76 @ 2.4 GHz; ~2x the single-core uplift of the old Pi 4 / Cortex-A72.)
DRONE_SPEED_MPS = 15.0                  # current drone cruise speed -> motion-blur + real-time tracking design envelope

RESOLUTION_PROFILES = {
    "ultra_fast": {
        "imgsz": (288, 512),
        "flops": "~3.0 GFLOPs (n-P2)",
        "pi5_fps": "~18 - 27 FPS (est.)",
        "desc": "Fastest inference and maximum FPS on Raspberry Pi 5 NCNN. Zero padding."
    },
    "optimal_edge": {
        "imgsz": (320, 576),
        "flops": "~3.8 GFLOPs (n-P2)",
        "pi5_fps": "~12 - 18 FPS (est.)",
        "desc": "Sweet spot of small-person recall and usable real-time Pi 5 speed."
    },
    "balanced": {
        "imgsz": (384, 672),
        "flops": "~5.2 GFLOPs (n-P2)",
        "pi5_fps": "~9 - 13 FPS (est.)",
        "desc": "High multi-person detection range for medium-altitude drone scenes."
    },
    "high_accuracy": {
        "imgsz": (480, 832),
        "flops": "~8.0 GFLOPs (n-P2)",
        "pi5_fps": "~5 - 8 FPS (est.)",
        "desc": "Maximum small-person range for high-altitude shots (use with tracker interpolation)."
    },
    "max_range": {                                   # [L3]
        "imgsz": (576, 1024),
        "flops": "~12 GFLOPs (n-P2)",
        "pi5_fps": "~3 - 5 FPS (est.)",
        "desc": "Longest range (0-45 m nadir). Needs tracker interpolation; check 8 GB VRAM at batch 4. "
               f"At {DRONE_SPEED_MPS:g} m/s cruise keep tracking smooth with optimal_edge / ultra_fast."
    },
}

DEPLOY_PROFILE = _ARGS.profile or os.environ.get("DEPLOY_PROFILE", "max_range")
if DEPLOY_PROFILE not in RESOLUTION_PROFILES:
    raise SystemExit(f"Unknown profile '{DEPLOY_PROFILE}'. Choose from {list(RESOLUTION_PROFILES)}")
DEPLOY_IMGSZ = RESOLUTION_PROFILES[DEPLOY_PROFILE]["imgsz"]

STUDENT_BATCH_BY_PROFILE = {
    "ultra_fast":    16,
    "optimal_edge":  12,
    "balanced":       8,
    "high_accuracy":  6,
    "max_range":      4,
}

# ====================================================================== PATHS
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
PROJECT_DIR = str(BASE_DIR / "runs_person")
# [B2] Versioned teacher run: the old "yolo11x_person_teacher" folder (trained on the buggy class
# merge) is left untouched; a fresh teacher is trained into "..._v2" on the corrected dataset.
RUN_NAME_TEACHER = "yolo11x_person_teacher_v2"
RUN_NAME_STUDENT = f"yolo11n_person_student_{DEPLOY_PROFILE}"

OUTPUT_DIR = BASE_DIR / "person_models"
DETECTOR_DIR = OUTPUT_DIR / "detector"
REID_DIR = OUTPUT_DIR / "reid"
# Run-scoped export layout (keeps each retrain's artifacts separate):
#   person_models/detector/<run>/{pt,onnx,ncnn}/  + deploy_info.json, pi_runtime_config.py
# Override the run name with DETECTOR_RUN (set it to "" for the old flat layout).
DETECTOR_RUN = os.environ.get("DETECTOR_RUN", "run2")


def _detector_run_dirs():
    """(run_dir, pt_dir, onnx_dir, ncnn_dir) for the current DETECTOR_DIR/DETECTOR_RUN."""
    run_dir = (DETECTOR_DIR / DETECTOR_RUN) if DETECTOR_RUN else DETECTOR_DIR
    return run_dir, run_dir / "pt", run_dir / "onnx", run_dir / "ncnn"

# ====================================================================== DETECTOR CONFIG
CAM_W, CAM_H = 1280, 720            # Native camera resolution (16:9)

# --- TEACHER (50-90M parameters constraint)
# Paths are overridable for portability: TEACHER_WEIGHTS / STUDENT_WEIGHTS env vars
# (or the same CLI defaults) instead of hardcoded local locations.
TEACHER_WEIGHTS = os.environ.get("TEACHER_WEIGHTS", str(BASE_DIR / "yolo11x.pt"))
TEACHER_CKPT_OVERRIDE = None        # set a path here to force a specific teacher checkpoint
TEACHER_CKPT = TEACHER_CKPT_OVERRIDE or str(Path(PROJECT_DIR) / RUN_NAME_TEACHER / "weights" / "best.pt")
TEACHER_IMGSZ = 1280
TEACHER_EPOCHS = 150
TEACHER_PATIENCE = 30
TEACHER_LR0 = 0.0005
TEACHER_BATCH = 2                   # global batch in DDP = 1/rank @1280 (2/rank OOMs in DDP on 6GB worker even with channels_last); nbs=64 accumulates
TEACHER_SIGNATURE_VERSION = 3       # bump when the dataset/class logic changes -> forces a retrain

# --- STUDENT (Runs on Raspberry Pi 5)
STUDENT_WEIGHTS = os.environ.get("STUDENT_WEIGHTS", str(BASE_DIR / "yolo11n.pt"))
IMGSZ = DEPLOY_IMGSZ
EPOCHS = int(os.environ.get("STUDENT_EPOCHS_OVERRIDE", "400"))
RECT_FINETUNE_EPOCHS = 20
PATIENCE = 50
STUDENT_LR0 = 0.01
STUDENT_BATCH = STUDENT_BATCH_BY_PROFILE[DEPLOY_PROFILE]

# --- DataLoader workers [C1]
# Ultralytics uses `workers * 2` for the VALIDATION loader. Under DDP each worker is a
# separate process with its own dataset copy + mosaic buffers, so keep these small to
# avoid RAM exhaustion on the 14 GB worker nodes.
STUDENT_WORKERS = 6
TEACHER_WORKERS = 5

# --- Evaluation / inference batch sizes (8GB VRAM safe values)
TEACHER_VAL_BATCH = 4
STUDENT_VAL_BATCH = 8
PSEUDO_BATCH = 1

# --- Offline Pseudo-Label Distillation Settings (Two-Zone IoU Filter)
PSEUDO_CONF = 0.6                   # confidence for normal-size persons
PSEUDO_CONF_SMALL = 0.45            # lower confidence for tiny persons (teacher is less sure there)
PSEUDO_SMALL_AREA = 0.002           # normalized box area below which PSEUDO_CONF_SMALL applies
PSEUDO_UNLABELED_IOU_MAX = 0.20
PSEUDO_TTA = True
PSEUDO_MAX_DET = 888
UNLABELED_DIR = None

# --- Online Knowledge Distillation Hyperparameters
KD_LAMBDA_CWD = 1.5
KD_LAMBDA_LOGIT = 1.0
KD_LAMBDA_DFL = 1.5
KD_TAU = 2.0
KD_WARMUP_EPOCHS = 10
KD_P2_FROM_TEACHER_P3 = True        # fallback: finest student stride <- teacher's finest feature (upsampled)

# [L1] Teacher-scale KD. The teacher was trained at 1280 px, but the deployed student network input
# (DEPLOY_IMGSZ, e.g. 832 px) is smaller, so the teacher saw persons ~0.65x smaller than its training
# scale. We feed it the batch upsampled to KD_TEACHER_IMGSZ (apparent person size matches its training
# scale; no new detail is created).
# COST: teacher forward is ~2.4x more expensive. Knobs below keep it affordable on an 8 GB laptop GPU.
KD_TEACHER_IMGSZ = 1280             # None / same as student size = old behaviour
KD_TEACHER_CHUNK = 2                # teacher micro-batch size (halves automatically on OOM)
KD_EVERY_N_BATCHES = 2              # run KD on every Nth batch (1 = every batch, slowest)
KD_MAX_STRIDE_RATIO = 1.6           # max allowed ratio between paired student/teacher effective strides

# --- Overfitting guard (student training only)
ENABLE_OVERFIT_STOP = True
OVERFIT_WINDOW = 4
OVERFIT_MIN_EPOCHS = 30
OVERFIT_MIN_VAL_RISE = 0.005
OVERFIT_REQUIRE_MAP_STALL = True
OVERFIT_MAP_MIN_DELTA = 0.0005
SKIP_RECT_FT_ON_OVERFIT = True

# --- SAHI Patch Slicing Settings  [L2]
# A patch window is (W/SLICE_ZOOM) x (H/SLICE_ZOOM) of the SOURCE image. Relative to the deployed full
# frame this is a controlled zoom: a person in a patch looks like it was filmed from 1/SLICE_ZOOM of
# the altitude. (The old fixed 640x360 window on 1920x1080 sources was a ~3x zoom.)
SLICE_ZOOM = 2.0
SLICE_MIN_PX = 480                  # skip sources whose window would be narrower (blurry upscales)
SLICE_OVERLAP = 0.25
SLICE_MAX_RATIO = 0.65              # per dataset (patches <= ratio * that dataset's train images)
SLICE_MAX_PER_IMAGE = 5
SLICE_MIN_PERSONS = 1                   # >=1 person per patch is enough for a zoomed (x2) supervision patch
SLICE_MAX_AMBIGUOUS = 1             # max half-visible (unlabeled) persons allowed in a patch

# --- Augmentations
FLIP_UD = 0.5 if CAMERA_MODE == "nadir" else 0.0
COPY_PASTE = 0.0                    # only effective with polygon (segmentation) labels
ENABLE_COARSE_DROPOUT = False       # can erase whole tiny persons while keeping the label

# --- Range feasibility model (0-45 m)  [L3]
ALTITUDE_MIN_M, ALTITUDE_MAX_M = 0.0, 45.0
PERSON_NADIR_M = 0.5                # top-down footprint of a person (shoulder width)
PERSON_OBLIQUE_K = 0.92             # ~1.3 m apparent height * sin(45 deg) for a 45-deg gimbal pitch
MIN_DETECTABLE_PX = 8               # below this, recall collapses
COMFORT_PX = 12                     # target size for reliable detection
DRONE_SPEED_MPS = 15.0              # current drone cruise speed -> motion-blur + real-time tracking design envelope

# --- Export
EXPORT_NCNN = True
EXPORT_ORT_OPTIMIZED = True
EXPORT_INT8 = False

# ====================================================================== REID CONFIG
REID_ARCH = "osnet_x0_5"
REID_IMGSZ = (256, 128)
REID_SOURCES = ["market1501"]
REID_ROOT = str(BASE_DIR / "reid-data")
REID_EPOCHS = 100
REID_BATCH = 32
REID_NUM_INSTANCES = 4
REID_LR = 3e-4
REID_FIXBASE_EPOCHS = 5
REID_WORKERS = 4                    # [C1] was 8; each Windows worker is a full process

# [NOTE] Domain gap: Market1501 = side-view surveillance crops. Aerial/nadir crops (often <24 px)
# are out of distribution; ReID is only useful up to ~5-10 m. For a 0-45 m drone pipeline, gate OSNet
# ReID to new-track initialisation + occlusion recovery and rely on motion (ByteTrack/IoU) above that.
# For best long-range tracking re-train on ~10k of YOUR OWN drone-captured crops (torchreid layout)
# and add it to REID_SOURCES.
# torchreid's Market1501 auto-download link is dead: place the data manually at
#   <REID_ROOT>/market1501/Market-1501-v15.09.15/

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIR_NAMES = {
    "train": ["train"],
    "valid": ["valid", "val", "validation"],
    "test":  ["test"],
}

# Person-size buckets (pixels at NETWORK input) for the recall breakdown
SIZE_BUCKETS = [("<8px", 0, 8), ("8-16px", 8, 16), ("16-32px", 16, 32), (">32px", 32, 1e9)]
RECALL_MAX_IMAGES = 1500


# ====================================================================== GPU MEMORY HELPERS
def free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class _ForceSingleRank:
    """Temporarily force every loaded ultralytics module's RANK/LOCAL_RANK to -1.

    Used for rank-0-only standalone validation/export while a DDP process
    group still exists. LOCAL_RANK must be forced too: with one GPU per node all
    ranks have LOCAL_RANK=0, so Ultralytics' torch_distributed_zero_first(0)
    would otherwise run an unpaired dist.barrier() on rank 0 only (deadlocking
    safe_val against followers). On exit, restore saved values and also fix
    modules imported for the first time *inside* the context (they captured -1).
    """

    def __enter__(self):
        import sys
        import ultralytics.utils as _uu

        self._orig = {a: int(getattr(_uu, a, -1)) for a in ("RANK", "LOCAL_RANK")}
        self._saved = {}
        for name, mod in list(sys.modules.items()):
            if mod is not None and (name == "ultralytics" or name.startswith("ultralytics.")):
                saved = {}
                for attr in ("RANK", "LOCAL_RANK"):
                    if hasattr(mod, attr):
                        try:
                            saved[attr] = getattr(mod, attr)
                            setattr(mod, attr, -1)
                        except Exception:
                            saved.pop(attr, None)
                if saved:
                    self._saved[mod] = saved
        return self

    def __exit__(self, exc_type, exc, tb):
        import sys
        for name, mod in list(sys.modules.items()):
            if mod is None or not (name == "ultralytics" or name.startswith("ultralytics.")):
                continue
            saved = self._saved.get(mod, {})
            for attr in ("RANK", "LOCAL_RANK"):
                if attr in saved:
                    try:
                        setattr(mod, attr, saved[attr])
                    except Exception:
                        pass
                elif hasattr(mod, attr):
                    try:
                        setattr(mod, attr, self._orig[attr])
                    except Exception:
                        pass
        return False


def _force_single_rank():
    return _ForceSingleRank()


def _wait_shared_file(path, timeout: float = 300.0, nonzero_only: bool = True):
    """Wait (non-zero ranks) for a checkpoint on sshfs to become visible/stable."""
    import time
    p = Path(path)
    if nonzero_only:
        _d, _r, _w = _ddp_rank_world()
        if _w <= 1 or _r == 0:
            return p
    deadline = time.time() + timeout
    last_sz = -1
    while time.time() < deadline:
        try:
            if p.exists() and p.is_file():
                sz = p.stat().st_size
                if sz > 0 and sz == last_sz:
                    return p
                last_sz = sz
        except OSError:
            pass
        time.sleep(1.0)
    if not p.exists():
        raise FileNotFoundError(f"[sshfs] timed out after {timeout:.0f}s waiting for {p}")
    return p


def _single_rank_val(model, batch: int, kwargs: dict):
    """Run model.val() on rank 0 with all ultralytics RANK globals forced to -1.

    RANK=-1 makes the validator build a full single-rank loader and use the
    single-process gather_stats path, so no DDP collective can deadlock.
    """
    if model is None:
        raise RuntimeError("_single_rank_val called with model=None on rank 0")
    with _force_single_rank():
        return model.val(batch=batch, **kwargs)


def safe_val(model, batch: int, **kwargs):
    """DDP-safe standalone validation.

    Audit fixes H3/H7: only rank 0 runs the validator (single-rank path, so an
    OOM can be retried locally without racing peers); the compact box metrics are
    broadcast to every rank so quick_val_map/evaluate_all agree everywhere. If
    rank 0 ultimately fails, the failure is broadcast so followers raise instead
    of hanging forever in a barrier.
    """
    import traceback
    import torch
    _ensure_process_group()
    dist, rank, world = _ddp_rank_world()
    ddp = dist is not None and dist.is_initialized() and world > 1

    if ddp and rank != 0:
        dist.barrier()
        obj = [None]
        dist.broadcast_object_list(obj, src=0)
        dist.barrier()
        payload = obj[0] or {}
        if isinstance(payload, dict) and payload.get("__error__"):
            raise RuntimeError(f"[safe_val] rank 0 validation failed: {payload['__error__']}")
        from types import SimpleNamespace
        return SimpleNamespace(box=SimpleNamespace(**payload), results_dict=dict(payload), speed={})

    b = max(1, int(batch))
    res, err = None, None
    try:
        while True:
            try:
                res = _single_rank_val(model, b, kwargs)
                break
            except torch.cuda.OutOfMemoryError:
                free_gpu()
                if b <= 1:
                    raise
                b = max(1, b // 2)
                print(f"[OOM] CUDA out of memory during validation - retrying with batch={b}", flush=True)
    except Exception as e:
        err = e
        traceback.print_exc()

    if ddp:
        if err is None:
            box = res.box
            payload = dict(mp=float(box.mp), mr=float(box.mr), map50=float(box.map50), map=float(box.map))
        else:
            payload = {"__error__": f"{type(err).__name__}: {err}"}
        dist.barrier()
        dist.broadcast_object_list([payload], src=0)
        dist.barrier()
    if err is not None:
        raise err
    return res


def estimate_decoded_bytes(images_dir) -> int:
    """Rough decoded-RAM footprint of an image dir (compressed JPEG bytes x ~10 expansion).

    Matches Ultralytics' own estimate for this dataset (~54 GB decoded for ~5.5 GB of JPEGs),
    which is why 'ram' caching silently falls back to no-cache on both laptops (15/14 GB RAM).
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total = 0
    try:
        for p in Path(images_dir).iterdir():
            if p.suffix.lower() in exts:
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except Exception:
        return 0
    return total * 10


def choose_cache(n_images: int, imgsz, mode: str = None, est_decoded_bytes: int = None):
    """
    Cache policy: 'ram' only if the decoded dataset truly fits in 50% of available RAM;
    otherwise fall back to 'disk' (Ultralytics .npy file cache) as the failsafe. mode='off'
    (used on the sshfs worker node) returns False = stream originals from disk + OS page cache,
    avoiding both ranks writing the same .npy files over the network.
    """
    if isinstance(mode, str) and mode.lower() == "off":
        return False
    side = max(imgsz) if isinstance(imgsz, (tuple, list)) else int(imgsz)
    est = est_decoded_bytes if est_decoded_bytes else n_images * side * side * 0.75 * 3
    try:
        import psutil
        avail = psutil.virtual_memory().available
    except Exception:
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if est and est <= avail * 0.5:
        return mode if mode in ("ram", "disk") else "ram"
    print(f"[cache] RAM cache needs ~{est / 1e9:.1f} GB decoded but only {avail / 1e9:.1f} GB RAM "
          f"available -> disk cache (failsafe)")
    return "disk"


# ====================================================================== EXPORT PRECISION COMPAT
def precision_kwargs(fp16: bool) -> dict:
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16 if fp16 else 32}
    except Exception:
        pass
    return {"half": bool(fp16)}


# ====================================================================== RANGE FEASIBILITY  [L3]
def person_px(alt_m: float, hfov_deg=None, net_w=None, mode=None) -> float:
    """Approximate person size (px) at the NETWORK input for a given altitude."""
    hfov = hfov_deg or CAMERA_HFOV_DEG
    net_w = net_w or DEPLOY_IMGSZ[1]
    mode = mode or CAMERA_MODE
    f = (net_w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    k = PERSON_NADIR_M if mode == "nadir" else PERSON_OBLIQUE_K
    return k * f / max(alt_m, 1e-6)


def range_feasibility(verbose: bool = True) -> dict:
    k = PERSON_NADIR_M if CAMERA_MODE == "nadir" else PERSON_OBLIQUE_K
    net_w = DEPLOY_IMGSZ[1]
    alts = sorted({5.0, 10.0, 20.0, 30.0, ALTITUDE_MAX_M})
    rows = {}
    for a in alts:
        px = person_px(a)
        rows[f"{a:g}m"] = round(px, 1)
    px_max = person_px(ALTITUDE_MAX_M)
    # lens HFOV that would give COMFORT_PX at the max altitude, at the current network width
    tan_half = (net_w / 2.0) * k / (COMFORT_PX * ALTITUDE_MAX_M)
    hfov_needed = 2.0 * math.degrees(math.atan(tan_half))
    # network width needed at the current lens to give COMFORT_PX at the max altitude
    width_needed = 2.0 * math.tan(math.radians(CAMERA_HFOV_DEG) / 2.0) * COMFORT_PX * ALTITUDE_MAX_M / k
    info = dict(
        camera_mode=CAMERA_MODE, hfov_deg=CAMERA_HFOV_DEG, network_width=net_w,
        person_px_by_altitude=rows,
        px_at_max_altitude=round(px_max, 1),
        hfov_for_comfort_at_max_alt_deg=round(hfov_needed, 1),
        network_width_for_comfort_at_max_alt=int(round(width_needed)),
    )
    if verbose:
        print(f"\n[Range] 0-{ALTITUDE_MAX_M:g} m  |  {CAMERA_MODE} camera, HFOV {CAMERA_HFOV_DEG:g} deg, "
              f"network {DEPLOY_IMGSZ[0]}x{DEPLOY_IMGSZ[1]} (profile '{DEPLOY_PROFILE}')")
        for a in alts:
            px = person_px(a)
            tag = "ok" if px >= COMFORT_PX else "marginal" if px >= MIN_DETECTABLE_PX else "POOR"
            print(f"    {a:5g} m : person ~{px:5.1f} px   [{tag}]")
        if px_max < COMFORT_PX:
            print(f"[Range] At {ALTITUDE_MAX_M:g} m persons are only ~{px_max:.1f} px. To reach {COMFORT_PX} px there:")
            print(f"        - use a lens with HFOV <= ~{hfov_needed:.0f} deg (you set {CAMERA_HFOV_DEG:g}), or")
            print(f"        - use a network ~{int(round(width_needed))} px wide "
                  f"(widest profile here: {max(p['imgsz'][1] for p in RESOLUTION_PROFILES.values())} px "
                  f"'max_range'; Pi 5 FPS drops to ~3-5), or")
            print(f"        - accept lower recall above ~{ALTITUDE_MAX_M * px_max / COMFORT_PX:.0f} m "
                  f"and rely on the tracker.")
    return info


# ====================================================================== DOWNLOAD
def download_all() -> dict:
    _dist, _rank, _world = _ddp_rank_world()
    folders = {}
    missing = []

    for i, extra in enumerate(EXTRA_DATASETS):
        extra_path = Path(extra).expanduser().resolve()
        if not extra_path.exists():
            print(f"[WARN] EXTRA_DATASETS[{i}] not found, skipping: {extra_path}")
            continue
        if not (extra_path / "data.yaml").exists():
            print(f"[WARN] EXTRA_DATASETS[{i}] missing data.yaml, skipping: {extra_path}")
            continue
        tag = f"extra_{i}_{extra_path.name}"
        folders[tag] = extra_path
        print(f">>> Extra dataset registered: '{tag}' -> {extra_path}")

    for d in DATASETS:
        loc = DATA_DIR / "raw" / d["tag"]
        folders[d["tag"]] = loc
        if FORCE_REDOWNLOAD or not (loc / "data.yaml").exists():
            missing.append(d)

    if missing:
        if _world > 1 and _rank != 0:
            # Only rank 0 downloads into the shared DATA_DIR; the other ranks
            # wait for the merged YAML handshake in merge_datasets().
            print(f"[DDP] rank {_rank}: skipping dataset download ({len(missing)} missing; rank 0 owns {DATA_DIR})")
            return folders
        api_key = os.environ.get("ROBOFLOW_API_KEY") or ROBOFLOW_INFERENCE_API_KEY
        if not api_key:
            raise SystemExit("Set the ROBOFLOW_API_KEY environment variable first.")
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        for d in missing:
            loc = folders[d["tag"]]
            if loc.exists():
                shutil.rmtree(loc)
            print(f"\n>>> Downloading '{d['tag']}': {d['workspace']}/{d['project']} v{d['version']}")
            rf.workspace(d["workspace"]).project(d["project"]).version(d["version"]).download(
                "yolov8", location=str(loc)
            )
    else:
        print("All datasets already on disk - skipping download.")
    return folders


# ====================================================================== MERGE & SAHI PATCH SLICING
def read_names(ds_dir: Path) -> list:
    cfg = yaml.safe_load((ds_dir / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n) for n in names]


def find_split(ds_dir: Path, split: str):
    for name in SPLIT_DIR_NAMES[split]:
        if (ds_dir / name / "images").exists():
            return ds_dir / name
    return None


def _kept_indices(names: list) -> dict:
    """class index -> 0 for every person-like class name (single-class datasets are assumed person)."""
    kept = {i: 0 for i, n in enumerate(names) if n.strip().lower() in KEEP_NAMES}
    if not kept and len(names) == 1:
        kept = {0: 0}
    return kept


def build_class_maps(folders: dict):
    """
    Keep ONLY person-like classes (KEEP_NAMES) and map them to class 0. All other classes are absent
    from the map and get dropped when labels are merged. [B3] Unknown class names (neither person nor in
    KNOWN_NON_PERSON) stop the run for confirmation.
    """
    maps = {}
    unknown = {}
    for tag, f in folders.items():
        names = read_names(f)
        kept = _kept_indices(names)
        dropped = [n for i, n in enumerate(names) if i not in kept]
        if kept and len(names) == 1 and names[0].strip().lower() not in KEEP_NAMES:
            print(f"[classes] {tag}: single class '{names[0]}' not in KEEP_NAMES -> assuming person")
        print(f"[classes] {tag}: KEEP {[names[i] for i in kept]}  |  DROP {dropped}")
        if not kept:
            print(f"[WARN] {tag}: no person-like class found in {names} - dataset will be SKIPPED. "
                  f"Add its person class name with --keep-names.")
        unk = [n for n in dropped if n.strip().lower() not in KNOWN_NON_PERSON]
        if unk and kept:
            unknown[tag] = unk
        maps[tag] = kept

    if unknown and CONFIRM_CLASS_MAP and not ASSUME_YES:
        print("\n[classes] These dropped class names are not on the known non-person list:")
        for tag, unk in unknown.items():
            print(f"    {tag}: {unk}")
        print("          If any of them is a person, re-run with --keep-names <name>. "
              "Otherwise continue (--yes skips this check).")
        if sys.stdin is not None and sys.stdin.isatty():
            if input("Continue with these classes dropped? [y/N] ").strip().lower() != "y":
                raise SystemExit("Aborted by user - adjust --keep-names and re-run.")
        else:
            raise SystemExit("Unrecognised class names and no interactive terminal: "
                             "re-run with --keep-names <person names> or --yes to accept.")
    return ["person"], maps


def teacher_signature(folders: dict) -> dict:
    """[B2] Fingerprint of what the teacher is trained on (kept class names per dataset + version)."""
    sig = {"version": TEACHER_SIGNATURE_VERSION, "keep_names": sorted(KEEP_NAMES), "datasets": {}}
    for tag, f in sorted(folders.items()):
        names = read_names(f)
        kept = _kept_indices(names)
        if kept:
            sig["datasets"][tag] = sorted(names[i] for i in kept)
    return sig


def _to_box_parts(parts):
    """
    [C3] Normalise one label row to exactly 5 columns: class cx cy w h.
      5 cols            -> as is
      6 cols            -> drop the trailing value (e.g. confidence)
      >=7 odd cols      -> polygon (cls x1 y1 x2 y2 ...) converted to its bounding box
    Returns None for anything malformed (non-numeric, wrong column count, degenerate box).
    """
    try:
        n = len(parts)
        if n == 5:
            vals = [float(v) for v in parts[1:5]]
            out = [parts[0]] + parts[1:5]
        elif n == 6:
            vals = [float(v) for v in parts[1:5]]
            out = [parts[0]] + parts[1:5]
        elif n >= 7 and (n - 1) % 2 == 0:
            xs = [float(v) for v in parts[1::2]]
            ys = [float(v) for v in parts[2::2]]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            vals = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
            out = [parts[0]] + [f"{v:.6f}" for v in vals]
        else:
            return None
    except ValueError:
        return None
    # Low audit: reject non-finite / out-of-image labels, not just degenerate dims.
    if not all(math.isfinite(v) for v in vals):
        return None
    cx, cy, w, h = vals
    if w <= 0 or h <= 0 or w > 1.0 or h > 1.0:
        return None
    if cx < 0.0 or cx > 1.0 or cy < 0.0 or cy > 1.0:
        return None
    if cx - w / 2 < -0.05 or cy - h / 2 < -0.05 or cx + w / 2 > 1.05 or cy + h / 2 > 1.05:
        return None
    try:
        if int(float(parts[0])) < 0:
            return None
    except (TypeError, ValueError):
        return None
    return out


def _starts(total: int, win: int, step: int) -> list:
    s = list(range(0, max(1, total - win + 1), step))
    if total - win > 0 and (not s or s[-1] != total - win):
        s.append(total - win)
    return s


def _slice_one_image(img_path: Path, img_dir: Path, lbl_dir: Path, remaining: int, rng: random.Random) -> int:
    """Write up to min(remaining, SLICE_MAX_PER_IMAGE) zoom-controlled patches. Returns patches written."""
    lbl_path = lbl_dir / f"{img_path.stem}.txt"
    if not lbl_path.exists():
        return 0
    _, boxes_xywhn = read_label_lines(lbl_path)
    if len(boxes_xywhn) == 0:
        return 0
    areas = boxes_xywhn[:, 2] * boxes_xywhn[:, 3]
    if not np.any(areas < 0.025):
        return 0

    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    H, W = img.shape[:2]
    sw, sh = int(round(W / SLICE_ZOOM)), int(round(H / SLICE_ZOOM))
    if sw < SLICE_MIN_PX:
        return 0                                       # source too small: patch would be a blurry upscale
    step_x = max(1, int(sw * (1.0 - SLICE_OVERLAP)))
    step_y = max(1, int(sh * (1.0 - SLICE_OVERLAP)))
    windows = [(x0, y0) for y0 in _starts(H, sh, step_y) for x0 in _starts(W, sw, step_x)]
    rng.shuffle(windows)

    abs_xyxy = xywhn_to_xyxy(boxes_xywhn) * np.array([W, H, W, H], dtype=np.float32)
    orig_area = (abs_xyxy[:, 2] - abs_xyxy[:, 0]) * (abs_xyxy[:, 3] - abs_xyxy[:, 1]) + 1e-6
    cap = min(remaining, SLICE_MAX_PER_IMAGE)
    written = 0

    for x0, y0 in windows:
        if written >= cap:
            break
        x1, y1 = x0 + sw, y0 + sh
        bx0 = np.clip(abs_xyxy[:, 0], x0, x1) - x0
        by0 = np.clip(abs_xyxy[:, 1], y0, y1) - y0
        bx1 = np.clip(abs_xyxy[:, 2], x0, x1) - x0
        by1 = np.clip(abs_xyxy[:, 3], y0, y1) - y0

        bw = np.maximum(0.0, bx1 - bx0)
        bh = np.maximum(0.0, by1 - by0)
        vis_ratio = (bw * bh) / orig_area

        keep = (vis_ratio >= 0.45) & (bw >= 4.0) & (bh >= 6.0)
        if np.sum(keep) < SLICE_MIN_PERSONS:
            continue

        # half-visible persons (5-45 % visible) would be unlabeled inside the patch
        ambiguous = (vis_ratio > 0.05) & (vis_ratio < 0.45) & (bw * bh >= 60.0)
        if int(np.sum(ambiguous)) > SLICE_MAX_AMBIGUOUS:
            continue

        crop_lines = []
        for k_idx in np.where(keep)[0]:
            cx_n = (bx0[k_idx] + bx1[k_idx]) / (2.0 * sw)
            cy_n = (by0[k_idx] + by1[k_idx]) / (2.0 * sh)
            w_n = bw[k_idx] / sw
            h_n = bh[k_idx] / sh
            crop_lines.append(f"0 {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}")

        patch_stem = f"{img_path.stem}__slice_{y0}_{x0}"
        cv2.imwrite(str(img_dir / f"{patch_stem}.jpg"), img[y0:y1, x0:x1])
        (lbl_dir / f"{patch_stem}.txt").write_text("\n".join(crop_lines) + "\n")
        written += 1
    return written


def generate_sahi_patches(img_dir: Path, lbl_dir: Path, max_ratio: float = SLICE_MAX_RATIO) -> int:
    """Patch budget is applied PER DATASET (tag = filename prefix before '__'), images visited randomly."""
    _dist, _rank, _world = _ddp_rank_world()
    if _world > 1 and _rank != 0:
        print(f"[DDP] rank {_rank}: skipping SAHI patch generation (rank 0 owns the merged dataset)")
        return 0
    rng = random.Random(42)
    groups = {}
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            groups.setdefault(p.stem.split("__", 1)[0], []).append(p)

    total = 0
    for tag, files in groups.items():
        rng.shuffle(files)
        budget = int(len(files) * max_ratio)
        n_tag = 0
        for img_path in files:
            if n_tag >= budget:
                break
            n_tag += _slice_one_image(img_path, img_dir, lbl_dir, budget - n_tag, rng)
        print(f"    SAHI patches [{tag}]: {n_tag} (budget {budget})")
        total += n_tag
    return total


def report_person_size_distribution(img_dir: Path, lbl_dir: Path, max_samples: int = 400) -> None:
    """[L2] Person size (px) as seen by the network during training: full frames vs SAHI patches."""
    from PIL import Image
    rng = random.Random(1)
    sz = max(DEPLOY_IMGSZ)
    full, patch = [], []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            (patch if "__slice_" in p.stem else full).append(p)

    def stats(files):
        if not files:
            return None
        files = rng.sample(files, min(max_samples, len(files)))
        sizes = []
        for p in files:
            try:
                with Image.open(p) as im:
                    iw, ih = im.size
            except Exception:
                continue
            _, b = read_label_lines(lbl_dir / f"{p.stem}.txt")
            if len(b) == 0:
                continue
            r = sz / max(iw, ih)
            sizes.extend(np.sqrt((b[:, 2] * iw) * (b[:, 3] * ih)) * r)
        if not sizes:
            return None
        a = np.array(sizes)
        return len(a), float(np.median(a)), float(np.percentile(a, 10)), float((a < MIN_DETECTABLE_PX).mean())

    print(f"\n[Sizes] person size at training input ({sz}px max side):")
    for name, files in (("full frames", full), ("SAHI patches", patch)):
        s = stats(files)
        if s is None:
            print(f"    {name:<13s}: n/a")
        else:
            print(f"    {name:<13s}: median {s[1]:5.1f} px | p10 {s[2]:5.1f} px | "
                  f"<{MIN_DETECTABLE_PX}px: {s[3] * 100:4.1f}%   (n={s[0]})")


def _run_token_path() -> Path:
    return DATA_DIR.parent / "output" / "run_token"


def _read_run_token():
    """Token written by nidar_launch_cluster.sh before any rank starts (shared sshfs)."""
    try:
        t = _run_token_path().read_text().strip()
        return t or None
    except OSError:
        return None


def _wait_merged_dataset(folders: dict):
    """Non-zero ranks: wait for rank 0's merge using a run-unique done marker.

    Audit fix (Medium): the old handshake only checked data_merged.yaml mtime
    stability, so a stale yaml from a previous launch could satisfy it. Rank 0
    now writes output/run_token at launch (or a per-process token), removes
    .merge_done, rebuilds, writes the yamls, and writes .merge_done == token
    LAST. Workers require the exact token plus the yaml mtime >= token mtime.
    """
    import time
    out_dir = DATA_DIR / "merged"
    merged_yaml = out_dir / "data_merged.yaml"
    token_path = DATA_DIR / ".merge_token"
    done_path = DATA_DIR / ".merge_done"
    run_token = _read_run_token()
    t_start = time.time()
    deadline = t_start + 3600
    print(f"[merge-wait] waiting for rank 0 merge (run_token={run_token or 'none'})...", flush=True)
    while time.time() < deadline:
        ok = False
        try:
            if merged_yaml.exists() and done_path.exists():
                done = done_path.read_text().strip()
                if run_token:
                    ok = done == run_token
                else:
                    tok = token_path.read_text().strip() if token_path.exists() else ""
                    ok = bool(tok) and done == tok and merged_yaml.stat().st_mtime >= token_path.stat().st_mtime - 1.0
                if ok:
                    ok = all((out_dir / f"data_test_{tag}.yaml").exists() for tag in folders)
        except OSError:
            ok = False
        if ok:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"[merge-wait] timed out waiting for rank 0 merge ({merged_yaml})")
    has_test = (out_dir / "test" / "images").exists()
    per_source = []
    for tag in folders:
        y = out_dir / f"data_test_{tag}.yaml"
        if y.exists():
            per_source.append((tag, str(y)))
    print("[merge-wait] merged dataset ready (token matched)", flush=True)
    return str(merged_yaml), has_test, per_source


def merge_datasets(folders: dict):
    _dist, _rank, _world = _ddp_rank_world()
    out_dir = DATA_DIR / "merged"
    merged_yaml = out_dir / "data_merged.yaml"
    if _world > 1 and _rank != 0:
        return _wait_merged_dataset(folders)

    # Rank 0: publish a unique merge token and clear the previous done marker
    # BEFORE touching the merged dir, so workers can never accept stale files.
    _tok = _read_run_token() or f"proc-{os.getpid()}-{int(__import__('time').time() * 1000)}"
    try:
        (DATA_DIR / ".merge_done").unlink(missing_ok=True)
        (DATA_DIR / ".merge_token").write_text(_tok)
    except OSError as e:
        print(f"[merge] WARNING: could not write merge token: {e}")

    if out_dir.exists():
        shutil.rmtree(out_dir)

    unified, maps = build_class_maps(folders)
    folders = {t: f for t, f in folders.items() if maps[t]}
    if not folders:
        raise SystemExit("No dataset contains a person-like class. Check KEEP_NAMES / --keep-names.")
    print(f"\nUnified classes ({len(unified)}): {unified}")

    counts = {}
    listing = {}
    bad_lines = 0
    dropped_other_class = 0

    for tag, f in folders.items():
        for split in ("train", "valid", "test"):
            src = find_split(f, split)
            if src is None:
                continue
            img_out = out_dir / split / "images"
            lbl_out = out_dir / split / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)
            n_img = n_box = 0
            for img in sorted((src / "images").iterdir()):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                new_stem = f"{tag}__{img.stem}"
                dst_img = img_out / (new_stem + img.suffix.lower())
                link_or_copy(img, dst_img)

                lines_out = []
                src_lbl = src / "labels" / (img.stem + ".txt")
                if src_lbl.exists():
                    for line in src_lbl.read_text().splitlines():
                        parts = line.split()
                        if not parts:
                            continue
                        try:
                            cid = int(float(parts[0]))
                        except ValueError:
                            bad_lines += 1
                            continue
                        if cid not in maps[tag]:
                            dropped_other_class += 1          # non-person class (car, van, ...)
                            continue
                        box_parts = _to_box_parts(parts)      # [C3] always exactly 5 columns
                        if box_parts is None:
                            bad_lines += 1
                            continue
                        box_parts[0] = str(maps[tag][cid])
                        lines_out.append(" ".join(box_parts))
                (lbl_out / (new_stem + ".txt")).write_text("\n".join(lines_out) + ("\n" if lines_out else ""))
                listing.setdefault((tag, split), []).append(str(dst_img.resolve()))
                n_img += 1
                n_box += len(lines_out)
            counts[(tag, split)] = [n_img, n_box]
            print(f"    {tag:<45s} {split:<5s}: {n_img:6d} images, {n_box:7d} person boxes")

    print(f"Dropped {dropped_other_class} non-person label lines, {bad_lines} malformed/unparsable lines.")

    if ENABLE_SAHI_SLICING and (out_dir / "train" / "images").exists():
        n_slices = generate_sahi_patches(out_dir / "train" / "images", out_dir / "train" / "labels")
        print(f"Generated {n_slices} zoom-controlled (x{SLICE_ZOOM:g}) SAHI training patches.")
    if (out_dir / "train" / "images").exists():
        report_person_size_distribution(out_dir / "train" / "images", out_dir / "train" / "labels")

    names_dict = {i: n for i, n in enumerate(unified)}
    has_test = (out_dir / "test" / "images").exists()
    cfg = dict(path=str(out_dir.resolve()), train="train/images", val="valid/images", nc=len(unified), names=names_dict)
    if has_test:
        cfg["test"] = "test/images"
    merged_yaml = out_dir / "data_merged.yaml"
    merged_yaml.write_text(yaml.safe_dump(cfg))

    per_source = []
    for tag in folders:
        imgs = listing.get((tag, "test"))
        if not imgs:
            continue
        lst = out_dir / f"test_{tag}.txt"
        lst.write_text("\n".join(imgs) + "\n")
        c = dict(cfg)
        c["test"] = str(lst.resolve())
        y = out_dir / f"data_test_{tag}.yaml"
        y.write_text(yaml.safe_dump(c))
        per_source.append((tag, str(y)))

    try:
        (DATA_DIR / ".merge_done").write_text(_tok)
        print(f"[merge] published done marker token={_tok}")
    except OSError as e:
        print(f"[merge] WARNING: could not write done marker: {e}")
    return str(merged_yaml), has_test, per_source


# ====================================================================== HELPERS
def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def log_state_dict_transfer(model, weights_path, tag="student"):
    """Log transferred vs skipped/shape-mismatched keys when loading pretrained weights.

    Ultralytics' YOLO.load() only copies keys that exist with an identical shape; this
    prints exactly what that means for the P2 student before the load happens.
    """
    try:
        from ultralytics.nn.tasks import torch_safe_load
        ckpt, _ = torch_safe_load(str(weights_path))
        src = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        src_sd = src.state_dict() if hasattr(src, "state_dict") else dict(src)
        dst_sd = model.state_dict()
    except Exception as e:
        print(f"[{tag} load] could not inspect {weights_path}: {e}")
        return
    transferred, skipped, mismatched = 0, [], []
    for k, v in src_sd.items():
        if k not in dst_sd:
            skipped.append(k)
        elif tuple(dst_sd[k].shape) == tuple(v.shape):
            transferred += 1
        else:
            mismatched.append(f"{k}: ckpt{tuple(v.shape)} -> model{tuple(dst_sd[k].shape)}")
    print(f"[{tag} load] {Path(weights_path).name}: {transferred} keys transferable, "
          f"{len(skipped)} absent in target, {len(mismatched)} shape-mismatched")
    for line in mismatched[:10]:
        print(f"[{tag} load]   shape mismatch {line}")
    if len(mismatched) > 10:
        print(f"[{tag} load]   ... {len(mismatched) - 10} more shape mismatches")
    if skipped:
        print(f"[{tag} load]   absent keys e.g.: {', '.join(skipped[:5])}")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def letterbox_info(src_w=CAM_W, src_h=CAM_H, dst=DEPLOY_IMGSZ) -> dict:
    if isinstance(dst, (int, float)):
        dst = (int(dst), int(dst))      # scalar imgsz (e.g. teacher 1280) -> square network input
    H, W = int(dst[0]), int(dst[1])
    r = min(W / src_w, H / src_h)
    new_w, new_h = round(src_w * r), round(src_h * r)
    pad_w, pad_h = W - new_w, H - new_h
    return dict(
        camera=[src_w, src_h],
        model_input_hw=[H, W],
        scale=r,
        scale_x=float(src_w / W),
        scale_y=float(src_h / H),
        resized_wh=[new_w, new_h],
        pad_left=pad_w // 2,
        pad_right=pad_w - pad_w // 2,
        pad_top=pad_h // 2,
        pad_bottom=pad_h - pad_h // 2,
        pad_value=114,
        zero_padding=(pad_w == 0 and pad_h == 0),
        profile=DEPLOY_PROFILE,
    )


def detect_strides() -> list:
    return [4, 8, 16, 32] if (USE_CUSTOM_P2_STUDENT and USE_P5_HEAD) else \
           [4, 8, 16] if USE_CUSTOM_P2_STUDENT else [8, 16, 32]


def expected_candidates() -> int:
    H, W = DEPLOY_IMGSZ
    return int(sum((H // s) * (W // s) for s in detect_strides()))


def build_p2_student_yaml() -> Path:
    """
    Student graph (n-scale):  P2/4, P3/8, P4/16 (+ P5/32 when USE_P5_HEAD).
    Layer map:
      0-10  backbone (10 = C2PSA, feeds the top-down path and the P5 branch)
      13 = P4 td, 16 = P3 td, 19 = P2 out, 22 = P3 out, 25 = P4 out, 28 = P5 out (optional)

    Pretrained weights are transferred by YOLO(...).load(STUDENT_WEIGHTS), not here.
    """
    # Keep generated configs out of the source tree (Low audit): canonical file
    # lives under OUTPUT_DIR on rank 0; other ranks use a local temp copy so
    # they never depend on sshfs write/visibility of the shared file.
    import tempfile
    _dist, _rank, _world = _ddp_rank_world()
    if _world > 1 and _rank != 0:
        p2_yaml_path = Path(tempfile.gettempdir()) / f"nidar_yolo11n_p2_person_rank{_rank}.yaml"
    else:
        p2_yaml_path = OUTPUT_DIR / "yolo11n_p2_person.yaml"
    head = [
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],   # 11
        [[-1, 6], 1, "Concat", [1]],                       # 12
        [-1, 2, "C3k2", [512, False]],                     # 13  P4 top-down
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],   # 14
        [[-1, 4], 1, "Concat", [1]],                       # 15
        [-1, 2, "C3k2", [256, False]],                     # 16  P3 top-down
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],   # 17
        [[-1, 2], 1, "Concat", [1]],                       # 18
        [-1, 2, "C3k2", [128, False]],                     # 19  P2/4 output
        [-1, 1, "Conv", [128, 3, 2]],                      # 20
        [[-1, 16], 1, "Concat", [1]],                      # 21
        [-1, 2, "C3k2", [256, False]],                     # 22  P3/8 output
        [-1, 1, "Conv", [256, 3, 2]],                      # 23
        [[-1, 13], 1, "Concat", [1]],                      # 24
        [-1, 2, "C3k2", [512, False]],                     # 25  P4/16 output
    ]
    if USE_P5_HEAD:
        head += [
            [-1, 1, "Conv", [512, 3, 2]],                  # 26
            [[-1, 10], 1, "Concat", [1]],                  # 27
            [-1, 2, "C3k2", [1024, True]],                 # 28  P5/32 output
            [[19, 22, 25, 28], 1, "Detect", ["nc"]],       # 29
        ]
    else:
        head += [[[19, 22, 25], 1, "Detect", ["nc"]]]      # 26

    cfg = {
        "nc": 1,
        "scales": {"n": [0.50, 0.25, 1024]},
        "backbone": [
            [-1, 1, "Conv", [64, 3, 2]],          # 0  P1/2
            [-1, 1, "Conv", [128, 3, 2]],         # 1  P2/4
            [-1, 2, "C3k2", [256, False, 0.25]],  # 2
            [-1, 1, "Conv", [256, 3, 2]],         # 3  P3/8
            [-1, 2, "C3k2", [512, False, 0.25]],  # 4
            [-1, 1, "Conv", [512, 3, 2]],         # 5  P4/16
            [-1, 2, "C3k2", [512, True]],         # 6
            [-1, 1, "Conv", [1024, 3, 2]],        # 7  P5/32
            [-1, 2, "C3k2", [1024, True]],        # 8
            [-1, 1, "SPPF", [1024, 5]],           # 9
            [-1, 2, "C2PSA", [1024]],             # 10
        ],
        "head": head,
    }
    _txt = yaml.safe_dump(cfg, sort_keys=False)
    if not p2_yaml_path.exists() or p2_yaml_path.read_text() != _txt:
        p2_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        _tmp = p2_yaml_path.with_name(f".{p2_yaml_path.name}.{os.getpid()}.tmp")
        _tmp.write_text(_txt)
        os.replace(_tmp, p2_yaml_path)
    return p2_yaml_path


# ====================================================================== TRAIN CONFIG
def _first_ok(*factories):
    for make in factories:
        try:
            return make()
        except (TypeError, ValueError):
            continue
    return None


def build_albumentations():
    augs = [
        _first_ok(lambda: A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.20)),
        _first_ok(lambda: A.MotionBlur(blur_limit=6, p=0.35)),
        _first_ok(lambda: A.GaussNoise(p=0.20)),
        _first_ok(
            lambda: A.ImageCompression(quality_range=(60, 95), p=0.25),
            lambda: A.ImageCompression(quality_lower=60, quality_upper=95, p=0.25),
        ),
        _first_ok(lambda: A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.30)),
    ]
    if ENABLE_COARSE_DROPOUT:
        augs.append(_first_ok(
            lambda: A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(4, 12), hole_width_range=(4, 12), p=0.15),
            lambda: A.CoarseDropout(max_holes=3, max_height=12, max_width=12, min_holes=1, p=0.15),
        ))
    return [a for a in augs if a is not None]


def base_train_args(device, data, imgsz, epochs, batch, patience, lr0, close_mosaic, name,
                    is_student=False, cache=None):
    # H1: ultralytics check_imgsz() collapses a (H, W) tuple to max(H, W) anyway
    # (not always: max_dim=1 keeps only the max). Pass a scalar max side plus
    # rect=True; rect batches then take the true 16:9 shape (e.g. 576x1024 for
    # max_range) without a misleading rectangular tuple in args.yaml.
    _rect = isinstance(imgsz, (tuple, list))
    train_imgsz = int(max(imgsz)) if _rect else int(imgsz)
    cpu_cap = os.cpu_count() or 4
    # H4: STUDENT_WORKERS=0 means in-process loading; max(1, ...) used to clamp it to 1.
    n_workers = max(0, min(STUDENT_WORKERS if is_student else TEACHER_WORKERS, cpu_cap))   # [C1]
    _cache_arg = cache if cache is not None else DATASET_CACHE
    if isinstance(_cache_arg, str) and _cache_arg.lower() == "off":
        _cache_arg = False            # stream originals from disk (+ OS page cache), no RAM/.npy cache

    args = dict(
        data=data,
        imgsz=train_imgsz,
        rect=_rect,
        epochs=epochs,
        batch=batch,
        nbs=64,
        device=device,
        workers=n_workers,                         # Ultralytics doubles this for the val loader
        project=PROJECT_DIR,
        name=name,
        exist_ok=True,
        single_cls=True,
        optimizer="SGD" if is_student else "AdamW",
        lr0=lr0,
        lrf=0.01,
        momentum=0.937,
        cos_lr=True,
        warmup_epochs=5 if is_student else 0.5,   # teacher: short warmup so grad-accumulation (and no_sync benefit) ramps fast
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        weight_decay=0.0005,
        box=8.5 if is_student else 7.5,
        cls=0.75 if is_student else 0.5,
        dfl=2.0 if is_student else 1.5,
        mosaic=1.0,
        close_mosaic=close_mosaic,
        mixup=0.0,                                  # disabled: convex MixUp destroys tight small-person boxes
        copy_paste=COPY_PASTE,                     # no-op on box-only labels
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.45,
        degrees=0.0,                               # rotation inflates tiny boxes; not used
        translate=0.1,
        scale=0.45,
        shear=0.0,
        perspective=0.0,
        flipud=FLIP_UD,                            # only >0 for CAMERA_MODE == "nadir"
        fliplr=0.5,
        patience=patience,
        amp=True,
        compile=False,                            # trialled: no sustained gain at batch=1/rank, added graph-break risk
        channels_last=True,                       # NHWC memory format: faster convs on Ampere/Blackwell tensor cores
        cache=_cache_arg,                         # 'ram' (fits) / 'disk' (.npy failsafe) / False (worker streaming)
        plots=False,                              # skip plot/label-jpg IO every epoch (dashboard uses results.csv)
        seed=42,
        deterministic=False,                      # seed/order fixed; deterministic algos disable cuDNN autotuning
    )
    if HAS_ALBUMENTATIONS:
        aug_list = build_albumentations()
        if aug_list:
            args["augmentations"] = aug_list
    # Reconcile the rectangular input with the 16:9 camera: every resolution
    # profile is derived from 1280x720, so a rect imgsz should need no padding.
    # channels_last (NHWC) + rect is supported by Ultralytics; the dry-run smoke
    # check exercises a forward/backward at this exact shape.
    if isinstance(imgsz, (tuple, list)):
        _lb = letterbox_info(dst=imgsz)
        if not _lb["zero_padding"]:
            print(f"[Resolution] WARNING: imgsz {tuple(int(x) for x in imgsz)} does not match the "
                  f"{CAM_W}x{CAM_H} camera aspect - letterbox pads "
                  f"{_lb['pad_left'] + _lb['pad_right']}x{_lb['pad_top'] + _lb['pad_bottom']} px")
    return args


# ====================================================================== TRAINING ENTRY (with failsafe)
def safe_train(train_fn, **kwargs):
    """Failsafe chain: if training raises (e.g. RAM-cache OOM), retry on the SAME GPU with
    disk streaming (cache=False, no RAM cache); only with --failsafe, retry once more on CPU.
    Disk streaming is always safe here: files are local on the master and page-cached via
    sshfs on the worker."""
    try:
        return train_fn(**kwargs)
    except Exception as e:
        # Never retry in-process after DDP init: a second train() call re-runs _setup_ddp ->
        # "trying to initialize the default process group twice". Fail fast instead.
        try:
            import torch.distributed as _dist
            _ddp_live = _dist.is_available() and _dist.is_initialized()
        except Exception:
            _ddp_live = False
        if _ddp_live:
            print(f"[Failsafe] training failed: {e} (DDP already initialized - not retrying in-process; restart required)")
            raise
        print(f"[Failsafe] training failed: {e} -> retrying with cache=False (disk streaming) on same device.")
        kwargs["cache"] = False
        try:
            return train_fn(**kwargs)
        except Exception as e2:
            if not FAULT_TORABLE:
                raise
            print(f"[Failsafe] disk-streaming retry failed: {e2} -> retrying with cache=False on CPU (--failsafe).")
            kwargs["cache"] = False
            kwargs["device"] = "cpu"
            return train_fn(**kwargs)


# ====================================================================== OFFLINE PSEUDO-LABELING
def xywhn_to_xyxy(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1, 4)
    out = np.empty_like(x)
    out[:, 0] = x[:, 0] - x[:, 2] / 2
    out[:, 1] = x[:, 1] - x[:, 3] / 2
    out[:, 2] = x[:, 0] + x[:, 2] / 2
    out[:, 3] = x[:, 1] + x[:, 3] / 2
    return out


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def read_label_lines(p):
    """
    Detection labels only (class cx cy w h). [C5] Rows that are not 5+ numeric columns are skipped, so
    the returned array is always a clean (N, 4) float32 array.
    """
    lines, boxes = [], []
    if p is not None and p.exists():
        for ln in p.read_text().splitlines():
            parts = ln.split()
            if len(parts) < 5:
                continue
            try:
                vals = [float(v) for v in parts[1:5]]
                cid = int(float(parts[0]))
            except (TypeError, ValueError):
                continue
            if cid < 0 or not all(math.isfinite(v) for v in vals):
                continue
            cx, cy, w, h = vals
            if w <= 0 or h <= 0 or w > 1.0 or h > 1.0 or not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                continue
            lines.append(" ".join(parts[:5]))
            boxes.append(vals)
    return lines, np.array(boxes, np.float32).reshape(-1, 4)


def is_valid_pseudo_box(w, h):
    if w < 0.003 or h < 0.005:
        return False
    aspect = w / (h + 1e-6)
    if aspect < 0.12 or aspect > 3.5:
        return False
    return True


def build_distill_dataset(teacher, merged_yaml: str, device) -> str:
    merged_dir = Path(yaml.safe_load(Path(merged_yaml).read_text())["path"])
    out = DATA_DIR / "distill"
    if out.exists():
        shutil.rmtree(out)
    img_out = out / "train" / "images"
    lbl_out = out / "train" / "labels"
    img_out.mkdir(parents=True)
    lbl_out.mkdir(parents=True)

    items = []
    for p in sorted((merged_dir / "train" / "images").iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            items.append((p, merged_dir / "train" / "labels" / (p.stem + ".txt"), p.stem))
    if UNLABELED_DIR and Path(UNLABELED_DIR).exists():
        extra = [p for p in sorted(Path(UNLABELED_DIR).rglob("*")) if p.suffix.lower() in IMG_EXTS]
        items += [(p, None, f"unl__{i:06d}") for i, p in enumerate(extra)]

    added = gt_total = rejected_dup = rejected_shape = rejected_conf = 0
    CH = PSEUDO_BATCH
    low_conf = min(PSEUDO_CONF, PSEUDO_CONF_SMALL)
    print(f"\nTeacher pseudo-labelling {len(items)} images "
          f"(conf>={PSEUDO_CONF}, tiny persons >={PSEUDO_CONF_SMALL}, TTA={PSEUDO_TTA}, chunk={CH})...")
    for s in range(0, len(items), CH):
        chunk = items[s:s + CH]
        results = teacher.predict(
            source=[str(c[0]) for c in chunk],
            imgsz=TEACHER_IMGSZ,
            conf=low_conf,
            iou=0.55,
            device=device,
            **precision_kwargs(device == 0),
            verbose=False,
            augment=PSEUDO_TTA,
            batch=CH,
            max_det=PSEUDO_MAX_DET,
        )
        for (img, lbl, stem), r in zip(chunk, results):
            lines, gt_xywhn = read_label_lines(lbl)
            gt_total += len(gt_xywhn)
            if len(r.boxes):
                t_xywhn = r.boxes.xywhn.cpu().numpy()
                t_cls = r.boxes.cls.cpu().numpy().astype(int)
                t_conf = r.boxes.conf.cpu().numpy()

                accepted_xywhn = list(gt_xywhn) if len(gt_xywhn) else []
                for box, c, conf in zip(t_xywhn, t_cls, t_conf):
                    if not is_valid_pseudo_box(box[2], box[3]):
                        rejected_shape += 1
                        continue
                    thr = PSEUDO_CONF_SMALL if (box[2] * box[3]) < PSEUDO_SMALL_AREA else PSEUDO_CONF
                    if conf < thr:
                        rejected_conf += 1
                        continue
                    if len(accepted_xywhn) > 0:
                        ious = iou_matrix(
                            xywhn_to_xyxy(box[None, :]),
                            xywhn_to_xyxy(np.array(accepted_xywhn, dtype=np.float32)),
                        )[0]
                        max_iou = float(ious.max())
                    else:
                        max_iou = 0.0

                    if max_iou < PSEUDO_UNLABELED_IOU_MAX:
                        lines.append(f"{c} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
                        accepted_xywhn.append(box)
                        added += 1
                    else:
                        rejected_dup += 1

            link_or_copy(img, img_out / (stem + img.suffix.lower()))
            (lbl_out / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))

    print(
        f"Distillation Dataset: {gt_total} GT boxes + {added} clean teacher boxes added "
        f"(rejected {rejected_dup} duplicates, {rejected_shape} invalid aspect/noise boxes, "
        f"{rejected_conf} low-confidence boxes)."
    )
    cfg = yaml.safe_load(Path(merged_yaml).read_text())
    cfg["path"] = str(out.resolve())
    cfg["train"] = "train/images"
    cfg["val"] = str((merged_dir / "valid" / "images").resolve())
    if "test" in cfg:
        cfg["test"] = str((merged_dir / "test" / "images").resolve())
    y = out / "data_distill.yaml"
    y.write_text(yaml.safe_dump(cfg))
    return str(y)


# --- rank-safe distill build (DDP) ---------------------------------------------
# datasets/distill lives on the master's disk; rank 1 reaches it over sshfs at the same path.
DISTILL_WAIT_TIMEOUT_S = 6 * 3600     # how long a non-zero rank may wait for rank 0's build


def _ddp_rank_world():
    """(dist module or None, rank, world_size) for this DDP job.

    Prefers the live default process group; falls back to RANK/WORLD_SIZE env
    when no group exists yet.
    """
    _d = None
    try:
        import torch.distributed as _d
        if _d.is_available() and _d.is_initialized():
            return _d, _d.get_rank(), _d.get_world_size()
    except Exception:
        _d = None
    try:
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
    except ValueError:
        world, rank = 1, 0
    return _d, rank, max(world, 1)


def _ensure_process_group():
    """Initialize the default process group from env (device_id + explicit timeout).

    Audit fix H7: pass device_id for NCCL, use NCCL_TIMEOUT_S for the PG timeout
    (not only the env), set the CUDA device, and barrier after init so every rank
    starts from the same point.
    """
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist
    try:
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        timeout_s = int(os.environ.get("NCCL_TIMEOUT_S", "10800"))
    except ValueError:
        print("[DDP] invalid RANK/WORLD_SIZE/LOCAL_RANK environment - running single-rank")
        return None
    if world <= 1:
        return None
    if not (0 <= rank < world):
        raise SystemExit(f"[DDP] invalid rank {rank} for world size {world}")
    import torch
    from datetime import timedelta

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    print(f"[DDP] initializing default process group (backend={backend}, rank={rank}/{world}, "
          f"timeout={timeout_s}s)...", flush=True)
    kwargs = dict(backend=backend, rank=rank, world_size=world, timeout=timedelta(seconds=timeout_s))
    if backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        kwargs["device_id"] = torch.device("cuda", local_rank)
    created = False
    try:
        dist.init_process_group(**kwargs)
        created = True
    except TypeError:
        # older torch without device_id
        kwargs.pop("device_id", None)
        try:
            dist.init_process_group(**kwargs)
            created = True
        except ValueError as e:
            if not dist.is_initialized():
                raise
            print(f"[DDP] process group already initialized, reusing it ({e})")
    except ValueError as e:
        if not dist.is_initialized():
            raise
        print(f"[DDP] process group already initialized, reusing it ({e})")
    if created and dist.is_initialized():
        dist.barrier()
    return dist


def build_distill_once(teacher, merged_yaml: str, device) -> str:
    """DDP-safe wrapper around build_distill_dataset: rank 0 owns the shared output dir.

    Every rank used to call build_distill_dataset(), which rmtree()s and recreates
    datasets/distill, so rank 1 could delete the tree rank 0 was still writing
    (FileNotFoundError) or collide in mkdir (FileExistsError) mid pseudo-labelling.
    Now only rank 0 writes; it publishes a run-unique marker afterwards and the other
    ranks poll for it (plain file polling, no collectives, so the 3 h NCCL watchdog is
    not involved) and then reuse the same YAML.
    """
    import time
    distill_dir = DATA_DIR / "distill"
    yaml_path = distill_dir / "data_distill.yaml"
    marker = distill_dir / ".build_done"
    dist, rank, world = _ddp_rank_world()

    # Ablation: no offline pseudo-labels -> train on the merged GT set. Every rank
    # takes this branch, so there is no rank handshake and no deadlock risk.
    if not ENABLE_PSEUDO_LABELS:
        cfg = yaml.safe_load(Path(merged_yaml).read_text())
        merged_dir = Path(cfg["path"])
        cfg["train"] = str((merged_dir / "train" / "images").resolve())
        cfg["val"] = str((merged_dir / "valid" / "images").resolve())
        if "test" in cfg:
            cfg["test"] = str((merged_dir / "test" / "images").resolve())
        distill_dir.mkdir(parents=True, exist_ok=True)
        gt_yaml = distill_dir / "data_gt_only.yaml"
        gt_yaml.write_text(yaml.safe_dump(cfg))
        print(f"[Distill] --no-pseudo: GT-only training set (no teacher pseudo-labels) -> {gt_yaml}")
        return str(gt_yaml)

    def _try_reuse(token_text: str) -> bool:
        # Reuse a previous complete build when it provably matches this run's inputs
        # (same merged train count, marker not older than the teacher checkpoint).
        # Pseudo-labelling 22k images costs ~30 min; config relaunches must not pay it.
        # Delete datasets/distill manually to force a rebuild.
        try:
            _merged_dir = Path(yaml.safe_load(Path(merged_yaml).read_text())["path"])
            _expected = sum(1 for p in (_merged_dir / "train" / "images").iterdir()
                            if p.is_file() and p.suffix.lower() in IMG_EXTS)
            _have = sum(1 for p in (distill_dir / "train" / "labels").iterdir()
                        if p.is_file() and p.suffix.lower() == ".txt") if (distill_dir / "train" / "labels").exists() else 0
            _ckpt = getattr(teacher, "ckpt_path", None)
            _fresh = True
            if _ckpt and Path(_ckpt).exists():
                _fresh = marker.exists() and marker.stat().st_mtime >= Path(_ckpt).stat().st_mtime
            if yaml_path.exists() and marker.exists() and _expected > 0 and _have == _expected and _fresh:
                marker.write_text(token_text)
                print(f"[Distill] rank 0 reusing existing distill dataset ({_have} images, "
                      f"matches merged train count) -> skipping pseudo-labelling")
                return True
        except Exception as e:
            print(f"[Distill] reuse check unavailable ({e}); rebuilding")
        return False

    if world <= 1:
        # Single-process runs use the same reuse rule as the DDP rank-0 owner.
        if _try_reuse(""):
            return str(yaml_path)
        try:
            marker.unlink(missing_ok=True)
            yaml_path.unlink(missing_ok=True)
        except OSError:
            pass
        out = build_distill_dataset(teacher, merged_yaml, device)
        try:
            marker.write_text("")
        except OSError as e:
            print(f"[Distill] WARNING: could not write {marker}: {e}")
        return out

    t_start = time.time()
    import torch
    token = time.time() if rank == 0 else 0.0
    if dist is not None and dist.is_initialized():
        try:
            dev = torch.device("cuda", device) if torch.cuda.is_available() else torch.device("cpu")
            t = torch.tensor([token], dtype=torch.float64, device=dev)
            dist.broadcast(t, src=0)
            token = float(t.item())
        except Exception as e:
            print(f"[Distill] token broadcast unavailable ({e}); falling back to marker-only handshake")
            token = None
    else:
        token = None  # no live group yet: marker + mtime handshake below

    if rank == 0:
        if _try_reuse("" if token is None else repr(token)):
            return str(yaml_path)
        try:
            marker.unlink(missing_ok=True)
            yaml_path.unlink(missing_ok=True)
        except OSError:
            pass
        out = build_distill_dataset(teacher, merged_yaml, device)
        try:
            marker.write_text("" if token is None else repr(token))
        except OSError as e:
            print(f"[Distill] WARNING: could not write {marker}: {e}")
        print(f"[Distill] rank 0 finished pseudo-labelling -> published {marker}")
        return out

    print(f"[Distill] rank {rank}: waiting for rank 0 to finish pseudo-labelling "
          f"(up to {DISTILL_WAIT_TIMEOUT_S // 3600} h)...")
    deadline = time.time() + DISTILL_WAIT_TIMEOUT_S
    while time.time() < deadline:
        try:
            if yaml_path.exists() and marker.exists():
                if token is not None:
                    ready = marker.read_text().strip() == repr(token)
                else:
                    # no broadcast possible: accept only a marker written after we started
                    # waiting (a stale marker from a previous run must not satisfy us;
                    # rank 0 also unlinks both files before building).
                    ready = marker.stat().st_mtime >= t_start
                if ready:
                    print(f"[Distill] rank {rank}: dataset ready -> {yaml_path}")
                    return str(yaml_path)
        except OSError:
            pass
        time.sleep(5)
    raise RuntimeError(
        f"[Distill] rank {rank} waited {DISTILL_WAIT_TIMEOUT_S // 3600} h for rank 0 to publish {marker}"
    )


# ====================================================================== KD LAYER AUTO-DETECTION
def _detect_head_source_indices(model):
    """Return the list of layer indices that feed the model's Detect head."""
    model = _unwrap_ddp(model)  # DDP wrapper has no .model; unwrap defensively
    try:
        from ultralytics.nn.modules.head import Detect
    except Exception:
        return []
    for m in reversed(model.model):
        if isinstance(m, Detect):
            f = getattr(m, "f", None)
            if isinstance(f, (list, tuple)):
                return [int(x) for x in f]
    return []


def _feature_strides_by_probe(model, probe_size=640):
    """One-shot forward pass to infer the stride of every Detect-head source layer."""
    import torch
    model = _unwrap_ddp(model)  # probe the bare module: no DDP collectives in a forward-only probe
    src_idxs = _detect_head_source_indices(model)
    strides = {}
    handles = []
    for idx in src_idxs:
        def hook(m, inp, out, k=idx):
            if torch.is_tensor(out) and out.dim() == 4:
                strides[k] = int(probe_size // out.shape[-1])
        if idx < len(model.model):
            handles.append(model.model[idx].register_forward_hook(hook))
    was_training = model.training
    try:
        model.eval()
        dummy = torch.zeros(1, 3, probe_size, probe_size, device=next(model.parameters()).device)
        with torch.no_grad():
            model(dummy)
    except Exception as e:
        print(f"[KD] Feature-stride probe failed: {e}")
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return strides


def _pair_by_effective_stride(s_by_stride: dict, t_by_stride: dict, kd_scale: float) -> list:
    """
    [L1] Pair student/teacher feature scales by EFFECTIVE stride. The teacher sees the batch upsampled
    by kd_scale, so a teacher feature of stride S covers S/kd_scale student-input pixels per cell.
    Greedy 1-to-1 matching on |log(student_stride / teacher_effective_stride)|, limited by
    KD_MAX_STRIDE_RATIO. A finer-than-teacher student scale falls back to the teacher's finest feature.
    """
    max_cost = math.log(KD_MAX_STRIDE_RATIO)
    cands = []
    for s_st, s_idx in s_by_stride.items():
        for t_st, t_idx in t_by_stride.items():
            t_eff = t_st / kd_scale
            cost = abs(math.log(s_st / t_eff))
            if cost <= max_cost + 1e-9:
                cands.append((cost, s_st, s_idx, t_st, t_idx, t_eff))
    cands.sort()
    used_s, used_t, meta = set(), set(), []
    for cost, s_st, s_idx, t_st, t_idx, t_eff in cands:
        if s_st in used_s or t_st in used_t:
            continue
        used_s.add(s_st)
        used_t.add(t_st)
        meta.append(dict(s_idx=s_idx, t_idx=t_idx, s_stride=s_st, t_stride=t_st,
                         t_eff=t_eff, ratio=s_st / t_eff, fallback=False))
    if KD_P2_FROM_TEACHER_P3 and t_by_stride:
        t_min = min(t_by_stride)
        t_eff = t_min / kd_scale
        for s_st, s_idx in sorted(s_by_stride.items()):
            if s_st not in used_s and s_st < t_eff / KD_MAX_STRIDE_RATIO:
                meta.append(dict(s_idx=s_idx, t_idx=t_by_stride[t_min], s_stride=s_st, t_stride=t_min,
                                 t_eff=t_eff, ratio=s_st / t_eff, fallback=True))
                used_s.add(s_st)
    meta.sort(key=lambda m: m["s_stride"])
    return meta


def detect_kd_layer_pairs(student_model, teacher_model, kd_scale: float = 1.0, verbose=True):
    """
    Returns (pairs, meta): pairs = [(student_idx, teacher_idx), ...], meta = per-pair dicts
    (strides, effective teacher stride, stride ratio, fallback flag) in the same order.
    """
    s_idxs = _detect_head_source_indices(student_model)
    t_idxs = _detect_head_source_indices(teacher_model)
    if not s_idxs or not t_idxs:
        return [], []

    s_strides = _feature_strides_by_probe(student_model)
    t_strides = _feature_strides_by_probe(teacher_model)

    s_by_stride, t_by_stride = {}, {}
    for i in s_idxs:
        if i in s_strides and s_strides[i] not in s_by_stride:
            s_by_stride[s_strides[i]] = i
    for i in t_idxs:
        if i in t_strides and t_strides[i] not in t_by_stride:
            t_by_stride[t_strides[i]] = i

    meta = _pair_by_effective_stride(s_by_stride, t_by_stride, kd_scale)
    pairs = [(m["s_idx"], m["t_idx"]) for m in meta]

    if verbose:
        print(f"\n[KD] {len(pairs)} feature pairs (teacher input scale x{kd_scale:.2f}):")
        for m in meta:
            how = "feature only, upsampled teacher" if m["fallback"] else "feature + head"
            print(f"    student stride {m['s_stride']:2d} [{m['s_idx']:2d}]  <->  teacher stride {m['t_stride']:2d} "
                  f"[{m['t_idx']:2d}] (effective {m['t_eff']:.1f}, ratio {m['ratio']:.2f})   ({how})")
        unmatched = sorted(set(s_by_stride) - {m["s_stride"] for m in meta})
        if unmatched:
            print(f"    student strides without a teacher pair (no KD signal): {unmatched}")

    return pairs, meta


def kd_scale_factor(batch_size: int, every_n: int = None) -> float:
    """Loss scale for cadence-skipped KD: ``batch_size * max(1, KD_EVERY_N_BATCHES)``.

    Online KD runs on 1 of every N batches (``KD_EVERY_N_BATCHES``). Multiplying
    the per-batch KD loss by N keeps the expected KD contribution per optimizer
    step identical to N=1; the ``batch_size`` factor preserves the Ultralytics
    "sum over the batch" loss convention (the GT loss is also summed over the
    batch). With N=1 this reduces exactly to ``batch_size`` (old behaviour).
    """
    n = max(1, int(KD_EVERY_N_BATCHES if every_n is None else every_n))
    return float(batch_size) * float(n)


_HEAD_FAIL_SEEN = set()


def _head_to_scale_maps(p, strict=False):
    """Ultralytics Detect output -> list of per-scale [B, 4*reg_max+nc, H, W] tensors.

    On an unknown output format this raises (strict=True) or returns None
    (strict=False) with a structured log line - never a silent fallback.
    """
    import torch

    def _fail(reason):
        msg = f"[Online KD][head] {reason}: type={type(p).__name__}"
        if isinstance(p, dict):
            msg += f", keys={sorted(p)}"
        elif isinstance(p, (list, tuple)):
            msg += ", elems=[" + ", ".join(
                f"{type(t).__name__}{tuple(t.shape) if torch.is_tensor(t) else ''}" for t in p) + "]"
        elif torch.is_tensor(p):
            msg += f", shape={tuple(p.shape)}"
        if strict:
            raise AssertionError(msg)
        if reason not in _HEAD_FAIL_SEEN:
            _HEAD_FAIL_SEEN.add(reason)
            print(msg + " -> head distillation skipped (identical warnings suppressed)")
        return None

    if isinstance(p, dict):
        # End-to-end Detect heads return {"one2many": {...}, "one2one": {...}} in
        # training. Distill the main one-to-many branch (boxes/scores/feats).
        if "one2many" in p or "one2one" in p:
            sub = p.get("one2many") or p.get("one2one")
            if isinstance(sub, dict):
                return _head_to_scale_maps(sub, strict=strict)
            return _fail("end2end head output has no one2many/one2one dict")
        boxes, scores, feats = p.get("boxes"), p.get("scores"), p.get("feats")
        if boxes is None or scores is None or feats is None:
            return _fail("dict head output missing boxes/scores/feats")
        sizes = [int(f.shape[2] * f.shape[3]) for f in feats]
        cat = torch.cat([boxes, scores], dim=1)
        if cat.shape[-1] != sum(sizes):
            return _fail(f"box/score width {cat.shape[-1]} != sum(feat cells) {sum(sizes)}")
        maps = [
            c.reshape(c.shape[0], c.shape[1], f.shape[2], f.shape[3])
            for c, f in zip(cat.split(sizes, dim=2), feats)
        ]
        assert all(m.dim() == 4 for m in maps), "[Online KD][head] non-4D scale map"
        return maps
    if isinstance(p, (list, tuple)) and len(p) > 0 and all(torch.is_tensor(t) and t.dim() == 4 for t in p):
        return list(p)
    return _fail("unrecognised Detect head output format")


def _resample_map(x, size, reduce="avg"):
    """[L1] Resize a [B,C,h,w] map to `size` (pool when shrinking, bilinear when growing)."""
    import torch.nn.functional as F
    size = (int(size[0]), int(size[1]))
    if tuple(x.shape[-2:]) == size:
        return x
    if x.shape[-2] >= size[0] and x.shape[-1] >= size[1]:
        return F.adaptive_max_pool2d(x, size) if reduce == "max" else F.adaptive_avg_pool2d(x, size)
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _rescale_dfl_probs(p, ratio: float):
    """
    [L1] DFL bins are in units of the head's stride. When the teacher's effective stride differs from
    the student's, student bin k corresponds to teacher bin k*ratio (ratio = s_stride / t_eff).
    p: [..., 16] probabilities. Returns a renormalised distribution over the student's bins.
    """
    import torch
    n = p.shape[-1]
    pos = (torch.arange(n, device=p.device, dtype=p.dtype) * ratio).clamp(0, n - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=n - 1)
    w = pos - lo.to(p.dtype)
    q = p[..., lo] * (1 - w) + p[..., hi] * w
    return q / (q.sum(-1, keepdim=True) + 1e-9)


# ====================================================================== ONLINE KD ENGINE
def _unwrap_ddp(model):
    """Return the module inside a DistributedDataParallel wrapper (or the model itself).

    Under cluster DDP the trainer hands callbacks a DDP-wrapped model (.module), which
    has no .model/.init_criterion of its own. KD hooks, the stride probe, and the
    criterion assignment must all operate on the unwrapped DetectionModel; hooks on its
    submodules still fire when DDP forwards through it.
    """
    return getattr(model, "module", model)


def _probe_kd_channels(s_model, t_model, layer_pairs, device, imgsz, kd_scale):
    """One no-grad forward of both models to measure channel counts for the CWD aligner.

    Runs under eval() so BatchNorm statistics are untouched, and removes every hook
    in a finally block with explicit logging.
    """
    import torch

    h, w = (imgsz if isinstance(imgsz, (tuple, list)) else (int(imgsz), int(imgsz)))
    h, w = int(h), int(w)
    s_ch, t_ch, handles = {}, {}, []
    try:
        for s_idx, _ in layer_pairs:
            handles.append(s_model.model[s_idx].register_forward_hook(
                lambda m, i, o, k=s_idx: s_ch.__setitem__(k, int(o.shape[1]))))
        for t_idx in sorted({t for _, t in layer_pairs}):
            handles.append(t_model.model[t_idx].register_forward_hook(
                lambda m, i, o, k=t_idx: t_ch.__setitem__(k, int(o.shape[1]))))
        kh = max(32, int(round(h * kd_scale / 32.0) * 32))
        kw = max(32, int(round(w * kd_scale / 32.0) * 32))
        was_training = s_model.training
        s_model.eval()
        t_model.eval()
        with torch.no_grad():
            s_model(torch.zeros(1, 3, h, w, device=device))
            t_model(torch.zeros(1, 3, kh, kw, device=device))
        if was_training:
            s_model.train()
    except Exception as e:
        print(f"[Online KD][setup] channel probe failed: {e}")
        return None, None
    finally:
        for hk in handles:
            try:
                hk.remove()
            except Exception as e:
                print(f"[Online KD][hooks] probe hook removal failed: {e}")
    return [s_ch.get(s) for s, _ in layer_pairs], [t_ch.get(t) for _, t in layer_pairs]


def _add_kd_to_loss_vector(gt_loss, kd_total):
    """Add a scalar KD term to ONE component of the 3-vector detection loss.

    Audit fix H6: Ultralytics' v8DetectionLoss returns [box, cls, dfl]*batch and
    the trainer does ``self.loss = loss.sum()``. Adding a scalar to the whole
    vector (``gt_loss + kd_total``) broadcasts it to all three components and
    the later .sum() triple-counts it. Keep the GT semantics and add KD once.
    """
    import torch
    if torch.is_tensor(gt_loss) and gt_loss.dim() == 1 and gt_loss.numel() == 3:
        return torch.cat([gt_loss[:1] + kd_total, gt_loss[1:]], dim=0)
    return gt_loss + kd_total


def _optimizer_step_with_extra(trainer, extra_params):
    """optimizer_step including the CWD aligner parameters.

    The aligner lives outside the trainer model/EMA, so:
      - its grads are not reduced by the outer DDP reducer: all-reduce AVG here
        (matching DDP's gradient averaging, with the trainer's world_size loss
        scaling already applied before backward);
      - clip_grad_norm_ must include it (else it can diverge freely).
    """
    import torch
    import torch.distributed as dist

    params = list(extra_params)
    ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    trainer.scaler.unscale_(trainer.optimizer)
    if ddp and params:
        try:
            dev = trainer.device
            has = torch.tensor([1 if any(p.grad is not None for p in params) else 0],
                               dtype=torch.int32, device=dev)
            dist.all_reduce(has, op=dist.ReduceOp.MAX)
            if int(has.item()) > 0:
                world = dist.get_world_size()
                for p in params:
                    g = p.grad if p.grad is not None else torch.zeros_like(p)
                    dist.all_reduce(g, op=dist.ReduceOp.SUM)
                    g.div_(world)
                    p.grad = g
        except Exception as e:
            print(f"[Online KD][opt] aligner gradient sync failed: {e}")
            raise
    all_params = list(trainer.model.parameters()) + params
    torch.nn.utils.clip_grad_norm_(all_params, max_norm=10.0)
    trainer.scaler.step(trainer.optimizer)
    trainer.scaler.update()
    trainer.optimizer.zero_grad()
    if getattr(trainer, "ema", None):
        trainer.ema.update(trainer.model)


def _cluster_symmetry_payload(extra=None):
    payload = {
        "deploy_profile": str(DEPLOY_PROFILE),
        "deploy_imgsz": [int(x) for x in DEPLOY_IMGSZ],
        "camera_mode": str(CAMERA_MODE),
        "student_batch": int(STUDENT_BATCH),
        "teacher_batch": int(os.environ.get("TEACHER_BATCH_OVERRIDE", TEACHER_BATCH)),
        "teacher_imgsz": int(os.environ.get("TEACHER_IMGSZ_OVERRIDE", TEACHER_IMGSZ)),
        "teacher_epochs": int(TEACHER_EPOCHS),
        "student_epochs": int(EPOCHS),
        "kd_enabled": bool(ENABLE_ONLINE_KD),
        "kd_chunk": int(KD_TEACHER_CHUNK),
        "kd_every": int(KD_EVERY_N_BATCHES),
        "kd_teacher_imgsz": None if KD_TEACHER_IMGSZ is None else int(KD_TEACHER_IMGSZ),
        "kd_lambda_cwd": float(KD_LAMBDA_CWD),
        "kd_lambda_logit": float(KD_LAMBDA_LOGIT),
        "kd_lambda_dfl": float(KD_LAMBDA_DFL),
        "kd_tau": float(KD_TAU),
        "kd_warmup_epochs": float(KD_WARMUP_EPOCHS),
        "kd_p2_from_teacher_p3": bool(KD_P2_FROM_TEACHER_P3),
        "pseudo_labels": bool(ENABLE_PSEUDO_LABELS),
        "sahi_slicing": bool(ENABLE_SAHI_SLICING),
        "rect_finetune": bool(ENABLE_RECT_FINETUNE),
        "rect_finetune_epochs": int(RECT_FINETUNE_EPOCHS),
        "eval_teacher": bool(EVAL_TEACHER),
        "custom_p2_student": bool(USE_CUSTOM_P2_STUDENT),
        "use_p5_head": bool(USE_P5_HEAD),
        "overfit_stop": bool(ENABLE_OVERFIT_STOP),
        "dataset_cache": str(DATASET_CACHE),
        "seed": 42,
    }
    if extra:
        payload.update(extra)
    return payload


def _assert_cluster_config_symmetry(stage: str = "startup", extra=None):
    dist, rank, world = _ddp_rank_world()
    if dist is None or not dist.is_initialized() or world <= 1:
        return
    payload = _cluster_symmetry_payload(extra)
    gathered = [None] * world
    dist.all_gather_object(gathered, payload)
    base = gathered[0]
    if any(g != base for g in gathered[1:]):
        keys = sorted({k for g in gathered for k in g})
        diffs = {k: [g.get(k) for g in gathered] for k in keys
                 if len({repr(g.get(k)) for g in gathered}) > 1}
        raise RuntimeError(f"[DDP] cluster config asymmetry at {stage} across ranks: {diffs}")
    print(f"[DDP] config symmetry OK at {stage}: {len(payload)} keys identical across {world} ranks")


def build_online_kd_callbacks(teacher_pt: Path):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ultralytics import YOLO

    class CWDFeatureAligner(nn.Module):
        """Foreground-masked Channel-Wise Distillation with 1x1 channel projectors."""
        def __init__(self, s_channels, t_channels, tau=2.0):
            super().__init__()
            self.tau = tau
            self.proj = nn.ModuleList([
                nn.Conv2d(sc, tc, kernel_size=1, bias=False)
                for sc, tc in zip(s_channels, t_channels)
            ])

        def forward(self, s_feats, t_feats):
            loss = 0.0
            for conv, sf, tf in zip(self.proj, s_feats, t_feats):
                sf_proj = conv(sf.float())
                tf_fp32 = _resample_map(tf.detach().float(), sf_proj.shape[-2:], "avg")

                B, C, H, W = tf_fp32.shape
                fg_mask = tf_fp32.pow(2).mean(dim=1, keepdim=True)
                fg_mask = (fg_mask / (fg_mask.amax(dim=(-2, -1), keepdim=True) + 1e-6)).clamp(min=0.25)

                s_log_p = F.log_softmax((sf_proj * fg_mask).reshape(B, C, -1) / self.tau, dim=-1)
                t_p = F.softmax((tf_fp32 * fg_mask).reshape(B, C, -1) / self.tau, dim=-1)
                loss += (self.tau ** 2) * F.kl_div(s_log_p, t_p, reduction="batchmean") / C
            return loss / max(1, len(s_feats))

    class DistillationCriterion:
        def __init__(self, base_criterion, student_model, teacher_model, trainer_ref,
                     layer_pairs, meta, kd_scale):
            self.base_criterion = base_criterion
            self.student_model = student_model
            self.teacher_model = teacher_model
            self.trainer_ref = trainer_ref
            self.layer_pairs = list(layer_pairs)
            self.meta = list(meta)
            self.kd_scale = float(kd_scale)
            self.chunk = max(1, int(KD_TEACHER_CHUNK))
            self.calls = 0
            self.kd_disabled = False
            self.s_head_pos = {idx: k for k, idx in enumerate(_detect_head_source_indices(student_model))}
            self.t_head_pos = {idx: k for k, idx in enumerate(_detect_head_source_indices(teacher_model))}
            self.cwd_aligner = None
            self.s_feats = {}
            self.s_handles = []
            self._aligner_registered = False
            self._warned_head = False
            self._warned_aligner = False

        def __deepcopy__(self, memo):
            return None

        def attach_student_hooks(self):
            self.remove_student_hooks()
            self.s_feats.clear()
            for s_idx, _ in self.layer_pairs:
                if s_idx < len(self.student_model.model):
                    h = self.student_model.model[s_idx].register_forward_hook(
                        lambda m, inp, out, k=s_idx: self.s_feats.__setitem__(k, out)
                    )
                    self.s_handles.append(h)

        def remove_student_hooks(self):
            for h in self.s_handles:
                try:
                    h.remove()
                except Exception as e:
                    print(f"[Online KD][hooks] student hook removal failed: {e}")
            self.s_handles.clear()

        def broadcast_aligner_from_rank0(self):
            if self.cwd_aligner is None:
                return
            dist, rank, world = _ddp_rank_world()
            if dist is None or not dist.is_initialized() or world <= 1:
                return
            try:
                for p in self.cwd_aligner.parameters():
                    dist.broadcast(p.data, src=0)
                for b in self.cwd_aligner.buffers():
                    dist.broadcast(b.data, src=0)
                print("[Online KD][setup] CWD aligner weights broadcast from rank 0")
            except Exception as e:
                print(f"[Online KD][setup] WARNING: aligner broadcast failed: {e}")

        def save_aligner_state(self, path):
            if self.cwd_aligner is None:
                return
            import torch
            path = Path(path)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                torch.save(self.cwd_aligner.state_dict(), tmp)
                os.replace(tmp, path)
            except Exception as e:
                print(f"[Online KD][ckpt] could not save aligner state to {path}: {e}")

        def load_aligner_state(self, path):
            if self.cwd_aligner is None:
                return False
            import torch
            path = Path(path)
            if not path.exists():
                return False
            try:
                state = torch.load(str(path), map_location="cpu", weights_only=True)
                self.cwd_aligner.load_state_dict(state)
                print(f"[Online KD][ckpt] restored CWD aligner state from {path}")
                return True
            except Exception as e:
                print(f"[Online KD][ckpt] WARNING: could not load aligner state from {path}: {e}")
                return False

        def register_aligner_params(self):
            """Register the CWD aligner with optimizer/scheduler ONCE, before training.

            Called from the on_train_start setup callback - never from __call__ -
            so there is no lazy mid-training param-group surgery.
            """
            if self._aligner_registered or self.cwd_aligner is None:
                return
            tr = self.trainer_ref
            opt = getattr(tr, "optimizer", None)
            if opt is None:
                print("[Online KD][setup] WARNING: no optimizer at on_train_start - "
                      "CWD aligner params NOT registered (CWD will run with frozen projectors)")
                return
            params = list(self.cwd_aligner.parameters())
            lr_k = float(tr.args.lr0)
            opt.add_param_group({
                "params": params,
                "lr": lr_k,
                "initial_lr": lr_k,
                "weight_decay": 0.0,
            })
            sch, lf = getattr(tr, "scheduler", None), getattr(tr, "lf", None)
            try:
                if sch is not None and lf is not None and hasattr(sch, "lr_lambdas") and hasattr(sch, "base_lrs"):
                    sch.lr_lambdas.append(lf)
                    sch.base_lrs.append(lr_k)
            except Exception as e:
                print(f"[Online KD][setup] scheduler registration failed: {e}")
            tr._cluster_optimizer_step_impl = lambda trainer, _p=params: _optimizer_step_with_extra(trainer, _p)
            if getattr(type(tr).optimizer_step, "__name__", "") != "_opt_step_counted":
                tr.optimizer_step = lambda _p=params: _optimizer_step_with_extra(tr, _p)
            self._aligner_registered = True
            print(f"[Online KD][setup] CWD aligner registered: "
                  f"{sum(p.numel() for p in params)} params, lr={lr_k:g}")

        def _run_teacher(self, imgs):
            """Teacher forward at its native scale, micro-batched. Returns (feature dict, head maps)."""
            x = imgs
            if abs(self.kd_scale - 1.0) > 1e-6:
                kh = int(round(imgs.shape[-2] * self.kd_scale / 32.0) * 32)
                kw = int(round(imgs.shape[-1] * self.kd_scale / 32.0) * 32)
                x = F.interpolate(imgs, size=(kh, kw), mode="bilinear", align_corners=False)

            cur, acc_f, acc_h = {}, {}, []
            handles = []
            try:
                for t_idx in sorted({t for _, t in self.layer_pairs}):
                    if t_idx < len(self.teacher_model.model):
                        handles.append(self.teacher_model.model[t_idx].register_forward_hook(
                            lambda m, inp, out, k=t_idx: cur.__setitem__(k, out.detach())))
                for i in range(0, x.shape[0], self.chunk):
                    cur.clear()
                    with torch.no_grad():
                        tp = self.teacher_model(x[i:i + self.chunk])
                    for k, v in cur.items():
                        acc_f.setdefault(k, []).append(v)
                    maps = _head_to_scale_maps(tp[1] if isinstance(tp, tuple) else tp)
                    if maps is None:
                        acc_h = None
                    elif acc_h is not None:
                        if not acc_h:
                            acc_h = [[] for _ in maps]
                        for lst, mp in zip(acc_h, maps):
                            lst.append(mp.detach())
            finally:
                for h in handles:
                    try:
                        h.remove()
                    except Exception as e:
                        print(f"[Online KD][hooks] teacher hook removal failed: {e}")
            feats = {k: torch.cat(v, 0) for k, v in acc_f.items()} if acc_f else {}
            heads = None if acc_h is None or not acc_h else [torch.cat(v, 0) for v in acc_h]
            return feats, heads

        def __call__(self, preds, batch):
            # Audit fix (Low): always remove per-batch hooks on ANY exception path.
            try:
                return self._call_impl(preds, batch)
            finally:
                self.remove_student_hooks()
                self.s_feats.clear()

        def _call_impl(self, preds, batch):
            gt_loss, loss_items = self.base_criterion(preds, batch)
            if not self.student_model.training:
                return gt_loss, loss_items
            self.calls += 1
            if self.kd_disabled or (self.calls % max(1, int(KD_EVERY_N_BATCHES)) != 0):
                return gt_loss, loss_items

            imgs = batch["img"]
            batch_size = imgs.shape[0]
            device = imgs.device
            local_ok = True
            kd_total = None
            try:
                t_feats, t_head = None, None
                while True:
                    try:
                        t_feats, t_head = self._run_teacher(imgs)
                        break
                    except torch.cuda.OutOfMemoryError:
                        free_gpu()
                        if self.chunk > 1:
                            self.chunk = 1
                            print("[Online KD] teacher OOM -> teacher micro-batch reduced to 1")
                            continue
                        raise

                # Gather paired features in self.layer_pairs order
                paired_s, paired_t = [], []
                for s_idx, t_idx in self.layer_pairs:
                    if s_idx in self.s_feats and t_idx in t_feats:
                        paired_s.append(self.s_feats[s_idx])
                        paired_t.append(t_feats[t_idx])

                if self.cwd_aligner is None and not self._warned_aligner:
                    print("[Online KD] WARNING: CWD aligner was not built at setup - feature loss disabled")
                    self._warned_aligner = True

                epoch = getattr(self.trainer_ref, "epoch", 0)
                warmup = min(1.0, float(epoch + 1) / float(max(1, KD_WARMUP_EPOCHS)))

                # ---- 1. CWD feature loss ----
                loss_cwd = torch.tensor(0.0, device=device)
                if self.cwd_aligner is not None and paired_s and len(paired_s) == len(paired_t):
                    loss_cwd = self.cwd_aligner(paired_s, paired_t) * KD_LAMBDA_CWD * warmup

                # ---- 2. Head BCKD + DFL ----
                loss_bckd = torch.tensor(0.0, device=device)
                loss_dfl_kd = torch.tensor(0.0, device=device)
                s_head = _head_to_scale_maps(preds[1] if isinstance(preds, tuple) else preds)

                if s_head is None or t_head is None:
                    if not self._warned_head:
                        print("[Online KD] WARNING: unrecognised Detect-head output format - "
                              "head logit/DFL distillation is skipped (CWD still active).")
                        self._warned_head = True
                else:
                    n_scales = 0
                    for m in self.meta:
                        if m["fallback"]:
                            continue                                  # feature-only pair
                        s_hidx = self.s_head_pos.get(m["s_idx"])
                        t_hidx = self.t_head_pos.get(m["t_idx"])
                        if s_hidx is None or t_hidx is None or s_hidx >= len(s_head) or t_hidx >= len(t_head):
                            continue
                        sf = s_head[s_hidx].float()
                        tf = t_head[t_hidx].detach().float()
                        size = sf.shape[-2:]
                        t_reg = _resample_map(tf[:, :-1], size, "avg")
                        t_cls = _resample_map(tf[:, -1:], size, "max")
                        s_cls = sf[:, -1:, :, :]
                        t_obj = torch.sigmoid(t_cls)
                        fg_weight = torch.maximum(t_obj, (t_obj - torch.sigmoid(s_cls)).abs()).detach()

                        bce_kd = F.binary_cross_entropy_with_logits(
                            s_cls / KD_TAU, torch.sigmoid(t_cls / KD_TAU), reduction="none")
                        loss_bckd = loss_bckd + (fg_weight * bce_kd).mean() * (KD_TAU ** 2)

                        if sf.shape[1] - 1 == 64 and t_reg.shape[1] == 64:
                            B, _, H, W = sf.shape
                            fg_mask = (t_obj > 0.30).squeeze(1)
                            if fg_mask.any():
                                s_dfl = sf[:, :64].permute(0, 2, 3, 1).reshape(B, H, W, 4, 16)[fg_mask]
                                t_dfl = t_reg.permute(0, 2, 3, 1).reshape(B, H, W, 4, 16)[fg_mask]
                                t_prob = _rescale_dfl_probs(F.softmax(t_dfl / KD_TAU, dim=-1), m["ratio"])
                                loss_dfl_kd = loss_dfl_kd + (KD_TAU ** 2) * F.kl_div(
                                    F.log_softmax(s_dfl / KD_TAU, dim=-1), t_prob, reduction="batchmean")
                        n_scales += 1

                    if n_scales:
                        loss_bckd = (loss_bckd / n_scales) * KD_LAMBDA_LOGIT * warmup
                        loss_dfl_kd = (loss_dfl_kd / n_scales) * KD_LAMBDA_DFL * warmup
                    elif not self._warned_head:
                        print("[Online KD] WARNING: no usable head scale pairs - head logit/DFL distillation skipped.")
                        self._warned_head = True

                # KD runs on every Nth batch only: scale by cadence (see kd_scale_factor).
                kd_total = (loss_cwd + loss_bckd + loss_dfl_kd) * kd_scale_factor(batch_size)
            except torch.cuda.OutOfMemoryError:
                free_gpu()
                local_ok = False

            # Coordinate OOM disable across ranks: an asymmetric kd_disabled changes
            # the backward graph / collective sequence and deadlocks DDP.
            dist, rank, world = _ddp_rank_world()
            if dist is not None and dist.is_initialized() and world > 1:
                try:
                    flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                    all_ok = bool(int(flag.item()))
                except Exception as e:
                    print(f"[Online KD] OOM flag all_reduce failed: {e}")
                    all_ok = False
            else:
                all_ok = local_ok
            if not all_ok:
                self.kd_disabled = True
                print("[Online KD] CUDA OOM in KD loss (coordinated across ranks) -> KD DISABLED "
                      "for the rest of training (GT loss continues).")
                return gt_loss, loss_items
            if kd_total is None:
                return gt_loss, loss_items
            return _add_kd_to_loss_vector(gt_loss, kd_total), loss_items

    state = {"criterion": None}

    def on_pretrain_routine_end(trainer):
        # Enforce identical KD/train config on every rank before building the engine.
        try:
            train_sz = trainer.args.imgsz
            train_sz = int(max(train_sz) if isinstance(train_sz, (list, tuple)) else train_sz)
            _assert_cluster_config_symmetry("kd-setup", {
                "trainer_imgsz": train_sz,
                "trainer_batch": int(trainer.batch_size),
                "trainer_epochs": int(trainer.epochs),
                "resume": bool(getattr(trainer, "resume", False)),
            })
        except RuntimeError:
            raise
        except Exception as e:
            print(f"[Online KD] config symmetry check skipped/failed: {e}")
        _wait_shared_file(teacher_pt)
        print(f"\n[Online KD] Loading frozen teacher '{teacher_pt.name}'...")
        t_yolo = YOLO(str(teacher_pt))
        t_model = t_yolo.model.to(trainer.device).eval()
        for p in t_model.parameters():
            p.requires_grad_(False)

        train_sz = trainer.args.imgsz
        train_sz = int(max(train_sz) if isinstance(train_sz, (list, tuple)) else train_sz)
        kd_sz = int(round((KD_TEACHER_IMGSZ or train_sz) / 32.0) * 32)
        kd_scale = kd_sz / float(train_sz)
        print(f"[Online KD] teacher input {kd_sz}px vs student {train_sz}px (x{kd_scale:.2f}), "
              f"teacher micro-batch {KD_TEACHER_CHUNK}, KD every {KD_EVERY_N_BATCHES} batch(es)")

        s_model = _unwrap_ddp(trainer.model)
        layer_pairs, meta = detect_kd_layer_pairs(s_model, t_model, kd_scale, verbose=True)
        if not layer_pairs:
            print("[Online KD] WARNING: no matching layers detected. Online KD will be DISABLED.")
            return

        base_crit = s_model.init_criterion()
        kd_crit = DistillationCriterion(base_crit, s_model, t_model, trainer, layer_pairs, meta, kd_scale)
        # Build the CWD aligner NOW (setup phase) instead of lazily on the first
        # training batch - its parameters are registered with the optimizer in
        # on_train_start, before any training step.
        s_ch, t_ch = _probe_kd_channels(s_model, t_model, layer_pairs, trainer.device,
                                       trainer.args.imgsz, kd_scale)
        if s_ch and t_ch and all(c is not None for c in list(s_ch) + list(t_ch)):
            kd_crit.cwd_aligner = CWDFeatureAligner(s_ch, t_ch, tau=KD_TAU).to(trainer.device)
            print(f"[Online KD] CWD aligner built at setup: {len(s_ch)} projector(s), "
                  f"{sum(p.numel() for p in kd_crit.cwd_aligner.parameters())} params")
        else:
            print("[Online KD] WARNING: channel probe failed - CWD feature loss will be disabled")
        # Sync initial aligner weights from rank 0; on resume also restore state.
        aligner_ckpt = Path(trainer.save_dir) / "weights" / "kd_aligner.pt"
        if getattr(trainer, "resume", False):
            _d, _r, _w = _ddp_rank_world()
            if _w <= 1 or _r == 0:
                kd_crit.load_aligner_state(aligner_ckpt)
        kd_crit.broadcast_aligner_from_rank0()
        s_model.criterion = kd_crit
        state["criterion"] = kd_crit
        state["aligner_ckpt"] = aligner_ckpt
        print(f"[Online KD] Engine attached with {len(layer_pairs)} feature-pair(s).")

    def on_train_start(trainer):
        # Setup phase: optimizer and scheduler exist, training has not stepped yet.
        if state["criterion"] is not None:
            state["criterion"].register_aligner_params()

    def on_train_batch_start(trainer):
        if state["criterion"] is not None:
            state["criterion"].attach_student_hooks()

    def on_train_batch_end(trainer):
        if state["criterion"] is not None:
            state["criterion"].remove_student_hooks()

    def on_model_save(trainer):
        # Rank 0 saves checkpoints; persist the out-of-model CWD aligner state too.
        crit = state["criterion"]
        if crit is not None:
            path = Path(trainer.save_dir) / "weights" / "kd_aligner.pt"
            crit.save_aligner_state(path)

    def on_train_end(trainer):
        crit = state["criterion"]
        if crit is not None:
            crit.remove_student_hooks()
            crit.save_aligner_state(Path(trainer.save_dir) / "weights" / "kd_aligner.pt")
            _unwrap_ddp(trainer.model).criterion = None
            state["criterion"] = None

    return {
        "on_pretrain_routine_end": on_pretrain_routine_end,
        "on_train_start": on_train_start,
        "on_train_batch_start": on_train_batch_start,
        "on_train_batch_end": on_train_batch_end,
        "on_model_save": on_model_save,
        "on_train_end": on_train_end,
    }


# ====================================================================== OVERFITTING GUARD
def build_overfit_guard():
    import torch

    state = dict(stopped=False, stop_epoch=None, reason="",
                 best_fit=-1.0, best_epoch=-1, train_hist=[], val_hist=[])

    def _train_loss(trainer):
        t = getattr(trainer, "tloss", None)
        if t is None:
            return None
        try:
            return float(torch.as_tensor(t).detach().float().sum().item())
        except Exception:
            return None

    def _val_loss(trainer):
        m = getattr(trainer, "metrics", None) or {}
        vals = [float(v) for k, v in m.items() if k.startswith("val/") and k.endswith("_loss")]
        return sum(vals) if vals else None

    def on_fit_epoch_end(trainer):
        epoch = int(trainer.epoch)
        n = OVERFIT_WINDOW

        fit = getattr(trainer, "fitness", None)
        if fit is not None and float(fit) > state["best_fit"] + OVERFIT_MAP_MIN_DELTA:
            state["best_fit"], state["best_epoch"] = float(fit), epoch

        if trainer.epochs - int(trainer.args.close_mosaic) == epoch:
            state["train_hist"].clear()
            state["val_hist"].clear()

        tl, vl = _train_loss(trainer), _val_loss(trainer)
        if tl is None or vl is None:
            return
        state["train_hist"].append(tl)
        state["val_hist"].append(vl)

        if len(state["train_hist"]) < n or (epoch + 1) < OVERFIT_MIN_EPOCHS:
            return

        tr = np.array(state["train_hist"][-n:])
        va = np.array(state["val_hist"][-n:])
        x = np.arange(n)
        tr_slope = float(np.polyfit(x, tr, 1)[0])
        va_slope = float(np.polyfit(x, va, 1)[0])
        va_rel = va_slope / (abs(va.mean()) + 1e-9)

        train_falling = tr_slope < 0
        val_rising = (va_rel > OVERFIT_MIN_VAL_RISE) and (va[-1] > va[0])
        map_stalled = (epoch - state["best_epoch"]) >= n

        if train_falling and val_rising:
            print(f"[Overfit Guard] epoch {epoch + 1}: train loss falling, val loss rising "
                  f"({va_rel * 100:+.2f}%/epoch); epochs since best mAP = {epoch - state['best_epoch']}")

        if train_falling and val_rising and (map_stalled or not OVERFIT_REQUIRE_MAP_STALL):
            state.update(
                stopped=True,
                stop_epoch=epoch + 1,
                reason=(f"over last {n} epochs: train loss {tr[0]:.4f}->{tr[-1]:.4f}, "
                        f"val loss {va[0]:.4f}->{va[-1]:.4f}, best mAP at epoch {state['best_epoch'] + 1}"),
            )
            trainer.stop = True
            print(f"\n[Overfit Guard] OVERFITTING DETECTED at epoch {epoch + 1} - stopping student training.\n"
                  f"                {state['reason']}")

    def on_train_end(trainer):
        if not state["stopped"]:
            return
        _run_dir, _pt_dir, _, _ = _detector_run_dirs()
        _pt_dir.mkdir(parents=True, exist_ok=True)
        for tag, src in (("best", trainer.best), ("last", trainer.last)):
            src = Path(src)
            if src.exists():
                dst = _pt_dir / f"student_overfit_stop_{tag}.pt"
                shutil.copy2(src, dst)
                print(f"[Overfit Guard] saved student {tag} weights -> {dst}")

    return {"on_fit_epoch_end": on_fit_epoch_end, "on_train_end": on_train_end}, state


# ====================================================================== EVALUATION
def compute_recall_breakdown(weights_path: Path, data_yaml: str, imgsz, crowd_min_count: int = 6) -> dict:
    """
    One pass over the validation images (random subset of at most RECALL_MAX_IMAGES):
      - crowd recall / precision on images with >= crowd_min_count persons
      - recall (IoU 0.5, conf 0.25) per person pixel-size bucket AT NETWORK INPUT SCALE
    """
    import torch
    from PIL import Image
    from ultralytics import YOLO

    cfg = yaml.safe_load(Path(data_yaml).read_text())
    base_path = Path(cfg["path"])
    val_rel = cfg.get("val", "valid/images")
    val_img_dir = Path(val_rel) if Path(val_rel).is_absolute() else (base_path / val_rel)
    val_lbl_dir = val_img_dir.parent / "labels"
    if not val_lbl_dir.exists():
        return {}

    items = []
    for img_p in sorted(val_img_dir.iterdir()):
        if img_p.suffix.lower() not in IMG_EXTS:
            continue
        _, boxes = read_label_lines(val_lbl_dir / f"{img_p.stem}.txt")
        if len(boxes) > 0:
            items.append((img_p, boxes))
    if not items:
        return {"crowd_images": 0}
    if len(items) > RECALL_MAX_IMAGES:
        items = random.Random(0).sample(items, RECALL_MAX_IMAGES)

    net_h, net_w = (imgsz if isinstance(imgsz, (tuple, list)) else (int(imgsz), int(imgsz)))
    use_half = torch.cuda.is_available()
    model = YOLO(str(weights_path))

    b_tp = [0] * len(SIZE_BUCKETS)
    b_n = [0] * len(SIZE_BUCKETS)
    c_tp = c_fp = c_fn = n_crowd = 0

    for img_p, gt_b in items:
        try:
            with Image.open(img_p) as im:
                iw, ih = im.size
        except Exception:
            continue
        r = min(net_w / iw, net_h / ih)
        gt_px = np.sqrt((gt_b[:, 2] * iw) * (gt_b[:, 3] * ih)) * r      # box "size" at network input

        res = model.predict(
            str(img_p), imgsz=imgsz, conf=0.25, iou=0.55, verbose=False, max_det=PSEUDO_MAX_DET,
            **precision_kwargs(use_half),
        )[0]
        pred_b = res.boxes.xywhn.cpu().numpy() if len(res.boxes) else np.zeros((0, 4), np.float32)

        # [C4] match only pairs with IoU >= 0.5 (no full GT x pred argsort)
        matched_gt, matched_pred = set(), set()
        if len(pred_b) > 0:
            ious = iou_matrix(xywhn_to_xyxy(gt_b), xywhn_to_xyxy(pred_b))
            gi, pi = np.nonzero(ious >= 0.50)
            if len(gi):
                for k in np.argsort(-ious[gi, pi]):
                    g, p = int(gi[k]), int(pi[k])
                    if g not in matched_gt and p not in matched_pred:
                        matched_gt.add(g)
                        matched_pred.add(p)
            del ious

        for gi_idx, sz in enumerate(gt_px):
            for bi, (_, lo, hi) in enumerate(SIZE_BUCKETS):
                if lo <= sz < hi:
                    b_n[bi] += 1
                    b_tp[bi] += int(gi_idx in matched_gt)
                    break

        if len(gt_b) >= crowd_min_count:
            n_crowd += 1
            tp = len(matched_gt)
            c_tp += tp
            c_fn += len(gt_b) - tp
            c_fp += len(pred_b) - len(matched_pred)

    del model
    free_gpu()

    out = {
        "recall_images": len(items),
        "size_recall": {
            name: {"recall": round(b_tp[i] / b_n[i], 4) if b_n[i] else None, "gt_count": b_n[i]}
            for i, (name, _, _) in enumerate(SIZE_BUCKETS)
        },
        "crowd_images": n_crowd,
    }
    if n_crowd:
        out["crowd_recall_iou50"] = round(float(c_tp / max(1, c_tp + c_fn)), 4)
        out["crowd_precision_iou50"] = round(float(c_tp / max(1, c_tp + c_fp)), 4)
    return out


def print_metrics(title: str, m, extra: dict = None) -> dict:
    res = dict(
        precision=float(m.box.mp),
        recall=float(m.box.mr),
        map50=float(m.box.map50),
        map50_95=float(m.box.map),
    )
    if extra:
        res.update(extra)
    print(f"\n===== {title} =====")
    print(f"Precision   : {res['precision']:.3f}")
    print(f"Recall      : {res['recall']:.3f}")
    print(f"mAP@0.5     : {res['map50']:.3f}")
    print(f"mAP@0.5:0.95: {res['map50_95']:.3f}")
    if extra and extra.get("crowd_images", 0) > 0 and "crowd_recall_iou50" in extra:
        print(f"Crowd Recall: {extra['crowd_recall_iou50']:.3f} ({extra['crowd_images']} dense scenes)")
    if extra and extra.get("size_recall"):
        print(f"Recall by person size at network input (IoU 0.5, conf 0.25, {extra.get('recall_images')} images):")
        for name, d in extra["size_recall"].items():
            rec = "n/a  " if d["recall"] is None else f"{d['recall']:.3f}"
            print(f"    {name:>8s}: {rec}   (GT n={d['gt_count']})")
    return res


def evaluate_all(weights, label, imgsz, data_yaml, has_test, per_source, val_batch=8) -> dict:
    import torch
    from ultralytics import YOLO
    use_half = torch.cuda.is_available()
    eval_rect = isinstance(imgsz, (tuple, list))
    # H1: check_imgsz() takes max_dim=1 for tuples and silently becomes square;
    # pass a scalar max side + rect=True (the true deploy box is still enforced
    # by DEPLOY_IMGSZ in compute_recall_breakdown / export / Pi config).
    val_sz = int(max(imgsz)) if eval_rect else int(imgsz)

    dist, rank, world = _ddp_rank_world()
    ddp = dist is not None and dist.is_initialized() and world > 1
    if ddp:
        if rank == 0:
            breakdown = compute_recall_breakdown(Path(weights), data_yaml, imgsz)
            _obj = [breakdown]
        else:
            _obj = [None]
        free_gpu()
        dist.broadcast_object_list(_obj, src=0)
        breakdown = _obj[0] or {}
    else:
        breakdown = compute_recall_breakdown(Path(weights), data_yaml, imgsz)
        free_gpu()

    m = YOLO(str(weights)) if not (ddp and rank != 0) else None
    # [C1] workers=2 for standalone validation (Ultralytics doubles it) - keeps Windows RAM in check
    common = dict(imgsz=val_sz, rect=eval_rect, verbose=False, workers=2, **precision_kwargs(use_half))
    res = {
        "val": print_metrics(
            f"{label} VALIDATION (merged)",
            safe_val(m, val_batch, data=data_yaml, split="val", **common),
            extra=breakdown,
        )
    }
    free_gpu()
    if has_test:
        res["test"] = print_metrics(
            f"{label} TEST (merged)",
            safe_val(m, val_batch, data=data_yaml, split="test", **common),
        )
        free_gpu()
        for tag, y in per_source:
            res[f"test_{tag}"] = print_metrics(
                f"{label} TEST ({tag} only)",
                safe_val(m, val_batch, data=y, split="test", **common),
            )
            free_gpu()
    del m
    free_gpu()
    return res


def quick_val_map(weights, data_yaml) -> float:
    """mAP@0.5:0.95 on the merged validation split at deploy size (used to pick the better checkpoint)."""
    import torch
    from ultralytics import YOLO
    dist, rank, world = _ddp_rank_world()
    ddp = dist is not None and dist.is_initialized() and world > 1
    # Non-zero ranks only participate in the collective broadcast inside safe_val;
    # they do not need to instantiate the model (and the checkpoint path may not be
    # visible on sshfs yet when rank 0 has just written it).
    m = YOLO(str(weights)) if not (ddp and rank != 0) else None
    r = safe_val(
        m, STUDENT_VAL_BATCH, data=data_yaml, split="val",
        imgsz=int(max(DEPLOY_IMGSZ)), rect=True,
        verbose=False, workers=2, **precision_kwargs(torch.cuda.is_available()),
    )
    if m is not None:
        del m
    free_gpu()
    return float(r.box.map)


# ====================================================================== EXPORT
def write_pi_runtime_config(path: Path) -> None:
    """[B4] Constants + helpers for the Pi 5 script, generated from the real export settings."""
    lb = letterbox_info()
    H, W = DEPLOY_IMGSZ
    code = f'''"""Auto-generated by the training script - do NOT edit by hand. Import this on the Raspberry Pi."""
import numpy as np

CAM_W, CAM_H = {CAM_W}, {CAM_H}
INPUT_H, INPUT_W = {H}, {W}
DETECT_STRIDES = {detect_strides()}          # use these if you decode raw head outputs yourself
NUM_CANDIDATES = {expected_candidates()}       # expected anchors; ONNX/NCNN output is (1, 5, NUM_CANDIDATES)
SCALE = {lb["scale"]!r}
RESIZED_W, RESIZED_H = {lb["resized_wh"][0]}, {lb["resized_wh"][1]}
PAD_LEFT, PAD_TOP = {lb["pad_left"]}, {lb["pad_top"]}
PAD_VALUE = {lb["pad_value"]}
NUM_CLASSES = 1
CAMERA_MODE = {CAMERA_MODE!r}
CAMERA_HFOV_DEG = {CAMERA_HFOV_DEG!r}
# Persons below ~{MIN_DETECTABLE_PX} px at the network input are unreliable; ~{COMFORT_PX} px is comfortable.
MIN_DETECTABLE_PX = {MIN_DETECTABLE_PX}


def letterbox(frame_bgr):
    """1280x720 BGR frame -> (INPUT_H, INPUT_W) letterboxed image (aspect preserved, pad value 114)."""
    import cv2
    resized = cv2.resize(frame_bgr, (RESIZED_W, RESIZED_H), interpolation=cv2.INTER_LINEAR)
    out = np.full((INPUT_H, INPUT_W, 3), PAD_VALUE, np.uint8)
    out[PAD_TOP:PAD_TOP + RESIZED_H, PAD_LEFT:PAD_LEFT + RESIZED_W] = resized
    return out


def boxes_to_camera(xyxy):
    """Boxes in network-input pixels (x1,y1,x2,y2) -> camera pixels (1280x720), clipped."""
    b = np.asarray(xyxy, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = ((b[:, [0, 2]] - PAD_LEFT) / SCALE).clip(0, CAM_W)
    b[:, [1, 3]] = ((b[:, [1, 3]] - PAD_TOP) / SCALE).clip(0, CAM_H)
    return b


def person_px_at_altitude(alt_m, hfov_deg=CAMERA_HFOV_DEG, mode=CAMERA_MODE):
    """Rough person size (px) at the network input for a given altitude."""
    import math
    f = (INPUT_W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    k = {PERSON_NADIR_M} if mode == "nadir" else {PERSON_OBLIQUE_K}
    return k * f / max(alt_m, 1e-6)
'''
    path.write_text(code)


def check_pi_runtime_config(cfg_path: Path) -> dict:
    """Validate the generated Pi runtime module by loading and exercising it.

    Raises are avoided here; the caller decides (rank 0) whether a failed check
    aborts the export. Verifies that the exported constants match this run's
    deployment settings and that letterbox/boxes_to_camera are consistent.
    """
    import numpy as np
    H, W = int(DEPLOY_IMGSZ[0]), int(DEPLOY_IMGSZ[1])
    lb = letterbox_info()
    res = {"ok": False, "reasons": [], "constants": {}}
    try:
        src = Path(cfg_path).read_text()
        code = compile(src, str(cfg_path), "exec")
        ns = {"__name__": "pi_runtime_config_check"}
        exec(code, ns)
    except Exception as e:
        res["reasons"].append(f"cannot load: {type(e).__name__}: {e}")
        return res
    checks = [
        ("CAM_W", int(CAM_W)), ("CAM_H", int(CAM_H)),
        ("INPUT_H", H), ("INPUT_W", W),
        ("NUM_CLASSES", 1),
        ("NUM_CANDIDATES", int(expected_candidates())),
        ("SCALE", lb["scale"]),
        ("PAD_LEFT", lb["pad_left"]), ("PAD_TOP", lb["pad_top"]),
        ("PAD_VALUE", lb["pad_value"]),
        ("RESIZED_W", lb["resized_wh"][0]), ("RESIZED_H", lb["resized_wh"][1]),
    ]
    for key, want in checks:
        got = ns.get(key)
        res["constants"][key] = got
        if got != want:
            res["reasons"].append(f"{key}={got!r} != {want!r}")
    got_strides = ns.get("DETECT_STRIDES")
    res["constants"]["DETECT_STRIDES"] = got_strides
    if list(got_strides or []) != list(detect_strides()):
        res["reasons"].append(f"DETECT_STRIDES={got_strides!r} != {detect_strides()!r}")
    if ns.get("CAMERA_MODE") != CAMERA_MODE:
        res["reasons"].append(f"CAMERA_MODE={ns.get('CAMERA_MODE')!r} != {CAMERA_MODE!r}")
    try:
        import cv2
        frame = np.zeros((CAM_H, CAM_W, 3), np.uint8)
        frame[:, :] = (1, 2, 3)
        out = ns["letterbox"](frame)
        if tuple(out.shape) != (H, W, 3):
            res["reasons"].append(f"letterbox shape {tuple(out.shape)} != {(H, W, 3)}")
        rw, rh = lb["resized_wh"]
        expected = np.full((H, W, 3), lb["pad_value"], np.uint8)
        expected[lb["pad_top"]:lb["pad_top"] + rh,
                 lb["pad_left"]:lb["pad_left"] + rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        if not np.array_equal(out, expected):
            res["reasons"].append("letterbox output does not match cv2.resize + padding")
        back = ns["boxes_to_camera"]([[lb["pad_left"], lb["pad_top"],
                                       lb["pad_left"] + rw, lb["pad_top"] + rh]])
        if not np.allclose(back, [[0.0, 0.0, float(CAM_W), float(CAM_H)]], atol=1.0):
            res["reasons"].append(f"boxes_to_camera round-trip {back.tolist()} != [[0,0,{CAM_W},{CAM_H}]]")
        px = ns["person_px_at_altitude"](10.0)
        if not (isinstance(px, (int, float)) and np.isfinite(px) and px > 0):
            res["reasons"].append(f"person_px_at_altitude(10) invalid: {px!r}")
    except Exception as e:
        res["reasons"].append(f"runtime helper failed: {type(e).__name__}: {e}")
    res["ok"] = not res["reasons"]
    return res


def check_onnx_candidates(onnx_path: Path) -> dict:
    """[B4] Verify ONNX I/O shape, output count/names, and a reference parity pass.

    Audit fix (Medium): the old check only inspected output[0]'s last dim. Now:
      - checker.check_model()
      - exactly one output, shape (1, 4+nc, expected_candidates)
      - input shape (1, 3, H, W) at DEPLOY_IMGSZ
      - output name is recorded; optional onnx.reference parity pass on a zero image
        (finite output of the exact expected shape).
    """
    import onnx
    import numpy as np

    H, W = DEPLOY_IMGSZ
    expect = expected_candidates()
    nc = 1
    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)

    def _dims(vi):
        out = []
        for d in vi.type.tensor_type.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                out.append(int(d.dim_value))
            elif d.HasField("dim_param") and d.dim_param:
                out.append(str(d.dim_param))
            else:
                out.append(-1)
        return out

    in_shapes = [_dims(i) for i in m.graph.input]
    out_shapes = [_dims(o) for o in m.graph.output]
    out_names = [o.name for o in m.graph.output]
    in_names = [i.name for i in m.graph.input]
    reasons = []
    if len(out_shapes) != 1:
        reasons.append(f"expected 1 output, got {len(out_shapes)}")
    out0 = out_shapes[0] if out_shapes else []
    if len(out0) != 3:
        reasons.append(f"output rank {len(out0)} != 3")
    else:
        if out0[-1] != expect:
            reasons.append(f"anchors {out0[-1]} != {expect}")
        if out0[1] != 4 + nc:
            reasons.append(f"channels {out0[1]} != {4 + nc}")
        if isinstance(out0[0], int) and out0[0] != 1:
            reasons.append(f"batch {out0[0]} != 1")
    in0 = in_shapes[0] if in_shapes else []
    if len(in0) != 4 or in0[1:] != [3, H, W] or (isinstance(in0[0], int) and in0[0] != 1):
        reasons.append(f"input shape {in0} != [1, 3, {H}, {W}]")

    parity = {"ran": False, "ok": None, "error": ""}
    try:
        from onnx.reference import ReferenceEvaluator
        x = np.zeros((1, 3, H, W), dtype=np.float32)
        y = ReferenceEvaluator(m).run(None, {in_names[0]: x})[0]
        parity["ran"] = True
        parity["ok"] = bool(tuple(y.shape) == (1, 4 + nc, expect) and np.isfinite(y).all())
        if not parity["ok"]:
            reasons.append(f"reference output shape/finite failed: {tuple(y.shape)}")
    except Exception as e:
        parity["error"] = f"ReferenceEvaluator unavailable/failed: {e}"

    ok = not reasons
    print(f"[Export check] ONNX in={in_shapes} out={out_shapes} names={out_names} "
          f"expected=(1,{4 + nc},{expect}); parity={parity.get('ok')} -> {'OK' if ok else 'MISMATCH: ' + '; '.join(reasons)}")
    return dict(onnx_input_shape=in_shapes, onnx_output_shape=out_shapes[0] if out_shapes else [],
                onnx_input_names=in_names, onnx_output_names=out_names,
                expected_candidates=expect, parity=parity, ok=ok, reasons=reasons)


def check_ncnn_export(ncnn_dir: Path) -> dict:
    """Inspect the exported NCNN .param/.bin and run a real CPU ncnn forward.

    Audit checks: the previous version only looked for a hardcoded "output0"
    substring, but PNNX names the final blob ``out0``. This parses the .param
    graph properly (header counts + last layer's output top), then loads the
    pair through the ncnn Python API and verifies the output is finite with
    shape (4 + nc, NUM_CANDIDATES) (ncnn drops the batch dimension).
    """
    import numpy as np

    H, W = DEPLOY_IMGSZ
    expect = expected_candidates()
    channels = 4 + 1
    params = sorted(ncnn_dir.rglob("*.param"))
    bins = sorted(ncnn_dir.rglob("*.bin"))
    res = dict(param=[str(p.relative_to(ncnn_dir)) for p in params],
               bin=[str(b.relative_to(ncnn_dir)) for b in bins],
               param_bytes=0, bin_bytes=0, output_blob="", layer_count=0,
               runtime=dict(ran=False, ok=False, shape=None, error=""),
               ok=False, reasons=[])
    if not params or not bins:
        res["reasons"].append("missing .param/.bin files")
        return res
    p0, b0 = params[0], bins[0]
    txt = p0.read_text(errors="replace")
    res["param_bytes"] = p0.stat().st_size
    res["bin_bytes"] = b0.stat().st_size
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) < 3 or lines[0] != "7767517":
        res["reasons"].append("bad .param header (expected magic 7767517)")
        res["ok"] = False
        return res
    try:
        hdr_layers, hdr_blobs = (int(x) for x in lines[1].split()[:2])
    except Exception:
        hdr_layers = hdr_blobs = -1
        res["reasons"].append(f"bad .param layer/blob header: {lines[1]!r}")
    res["layer_count"] = max(0, len(lines) - 2)
    if hdr_layers != res["layer_count"]:
        res["reasons"].append(f"header layer count {hdr_layers} != parsed {res['layer_count']}")
    # Last layer: Type Name bottom_count top_count bottoms... tops... params...
    try:
        tok = lines[-1].split()
        n_bot, n_top = int(tok[2]), int(tok[3])
        tops = tok[4 + n_bot:4 + n_bot + n_top]
        res["output_blob"] = tops[-1] if tops else ""
    except Exception as e:
        res["reasons"].append(f"cannot parse last .param layer: {e}")
    if not res["output_blob"]:
        res["reasons"].append("no output blob on last .param layer")
    if res["param_bytes"] < 200:
        res["reasons"].append("param file too small")
    if res["bin_bytes"] < 100_000:
        res["reasons"].append(f"bin file too small ({res['bin_bytes']} bytes)")
    if res["output_blob"]:
        try:
            import ncnn
            net = ncnn.Net()
            net.opt.num_threads = 2
            if net.load_param(str(p0)) != 0:
                raise RuntimeError("ncnn load_param failed")
            if net.load_model(str(b0)) != 0:
                raise RuntimeError("ncnn load_model failed")
            dummy = np.zeros((3, H, W), dtype=np.float32)
            with net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(dummy).clone())
                ret, out = ex.extract(res["output_blob"])
            arr = np.array(out)
            res["runtime"].update(ran=True, shape=list(arr.shape))
            ok_shape = (arr.ndim == 2 and tuple(arr.shape) == (channels, expect)) or \
                       (arr.ndim == 3 and tuple(arr.shape) == (1, channels, expect))
            if ret != 0:
                res["reasons"].append(f"ncnn extract {res['output_blob']} returned {ret}")
            if not ok_shape:
                res["reasons"].append(f"ncnn output shape {tuple(arr.shape)} != ({channels}, {expect})")
            if not np.isfinite(arr).all():
                res["reasons"].append("ncnn output contains non-finite values")
            res["runtime"]["ok"] = bool(ret == 0 and ok_shape and np.isfinite(arr).all())
        except Exception as e:
            res["runtime"]["error"] = f"{type(e).__name__}: {e}"
            res["reasons"].append(f"ncnn runtime check failed: {res['runtime']['error']}")
    res["ok"] = not res["reasons"]
    return res


def export_detector(best_pt: Path, merged_yaml: str, student_metrics: dict) -> None:
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    import onnx

    # Audit fix H3: only rank 0 exports/writes the shared output dir. Followers
    # wait in ONE broadcast_object_list(src=0) at the end. Rank 0 always enters
    # it (even after an exception) and broadcasts its error, so a failed export
    # can never leave the other ranks hung at an unmatched barrier.
    dist, rank, world = _ddp_rank_world()
    ddp = dist is not None and dist.is_initialized() and world > 1
    if ddp and rank != 0:
        status = [None]
        dist.broadcast_object_list(status, src=0)
        if status[0]:
            raise RuntimeError(f"[Export] rank 0 export failed: {status[0]}")
        print("[Export] rank 0 finished export; followers exiting export_detector", flush=True)
        return

    err = None
    try:
        run_dir, pt_dir, onnx_dir, ncnn_dir = _detector_run_dirs()
        for _d in (run_dir, pt_dir, onnx_dir, ncnn_dir):
            _d.mkdir(parents=True, exist_ok=True)
        best = YOLO(str(best_pt))
        H, W = DEPLOY_IMGSZ
        stem = f"person_{Path(STUDENT_WEIGHTS).stem}_{H}x{W}_{DEPLOY_PROFILE}"
        files = {}
        shutil.copy2(best_pt, pt_dir / "student_best.pt")
        files["pytorch"] = "pt/student_best.pt"

        # Only invoke onnxslim if it is already installed; YOLO_AUTOINSTALL=false also
        # blocks the implicit pip install path.
        try:
            import importlib.util
            _have_onnxslim = importlib.util.find_spec("onnxslim") is not None
        except Exception:
            _have_onnxslim = False
        kw = dict(
            format="onnx", imgsz=DEPLOY_IMGSZ, opset=17, simplify=_have_onnxslim, dynamic=False, batch=1,
            **precision_kwargs(False),
        )
        if "end2end" in DEFAULT_CFG_DICT:
            kw["end2end"] = False
        onnx_src = Path(best.export(**kw))
        onnx_path = onnx_dir / f"{stem}.onnx"
        shutil.copy2(onnx_src, onnx_path)
        onnx.checker.check_model(onnx.load(str(onnx_path)))
        files["onnx_fp32"] = f"onnx/{onnx_path.name}"
        onnx_check = check_onnx_candidates(onnx_path)
        if not onnx_check.get("ok"):
            raise RuntimeError(f"ONNX export check failed: {onnx_check.get('reasons')}")

        if EXPORT_ORT_OPTIMIZED:
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
                ort_path = onnx_dir / f"{stem}_ort.onnx"
                so.optimized_model_filepath = str(ort_path)
                ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
                files["onnx_ort_optimized"] = f"onnx/{ort_path.name}"
            except Exception as e:
                print("ORT optimization failed:", e)

        ncnn_check = None
        if EXPORT_NCNN:
            try:
                ncnn_src = Path(best.export(
                    format="ncnn", imgsz=DEPLOY_IMGSZ, **precision_kwargs(True)
                ))
                ncnn_dst = ncnn_dir / f"{stem}_ncnn_model"
                if ncnn_dst.exists():
                    shutil.rmtree(ncnn_dst)
                shutil.copytree(ncnn_src, ncnn_dst)
                ncnn_check = check_ncnn_export(ncnn_dst)
                print(f"[Export check] NCNN layers={ncnn_check['layer_count']} "
                      f"param={ncnn_check['param_bytes']}B bin={ncnn_check['bin_bytes']}B "
                      f"output={ncnn_check['output_blob']} runtime={ncnn_check['runtime']} -> "
                      f"{'OK' if ncnn_check['ok'] else 'FAIL: ' + '; '.join(ncnn_check['reasons'])}")
                if not ncnn_check["ok"]:
                    raise RuntimeError(f"NCNN export check failed: {ncnn_check['reasons']}")
                files["ncnn"] = f"ncnn/{ncnn_dst.name}"
                print("\n>>> NCNN model exported to:", ncnn_dst)
                print(f"    [PRIMARY RUNTIME FOR PI 5: ARM NEON + FP16 storage. "
                      f"Estimated {RESOLUTION_PROFILES[DEPLOY_PROFILE]['pi5_fps']} - "
                      f"BENCHMARK ON TARGET BEFORE PRODUCTION]")
            except Exception as e:
                print("NCNN export failed:", e)
                raise RuntimeError(f"NCNN export failed: {e}") from e

        cfg_path = run_dir / "pi_runtime_config.py"
        write_pi_runtime_config(cfg_path)
        pi_check = check_pi_runtime_config(cfg_path)
        print(f"[Export check] Pi runtime config {cfg_path.name}: "
              f"{'OK' if pi_check['ok'] else 'FAIL: ' + '; '.join(pi_check['reasons'])}")
        if not pi_check["ok"]:
            raise RuntimeError(f"Pi runtime config check failed: {pi_check['reasons']}")
        files["pi_runtime_config"] = cfg_path.name
        print(f">>> Pi runtime config written: {cfg_path}  (copy it next to your Pi script)")

        info = dict(
            profile=DEPLOY_PROFILE,
            profile_details=RESOLUTION_PROFILES[DEPLOY_PROFILE],
            student=STUDENT_WEIGHTS,
            teacher=TEACHER_WEIGHTS,
            online_kd_enabled=ENABLE_ONLINE_KD,
            kd_teacher_imgsz=KD_TEACHER_IMGSZ,
            sahi_slicing_enabled=ENABLE_SAHI_SLICING,
            sahi_zoom=SLICE_ZOOM,
            extra_datasets=[str(p) for p in EXTRA_DATASETS],
            keep_names=sorted(KEEP_NAMES),
            camera_mode=CAMERA_MODE,
            detect_strides=detect_strides(),
            onnx_check=onnx_check,
            ncnn_check=ncnn_check,
            pi_check=pi_check,
            range_feasibility=range_feasibility(verbose=False),
            files=files,
            letterbox=letterbox_info(),
            student_metrics=student_metrics,
            pi_recommendations=[
                f"Profile '{DEPLOY_PROFILE}': {DEPLOY_IMGSZ} estimated at {RESOLUTION_PROFILES[DEPLOY_PROFILE]['pi5_fps']}. "
                f"MEASURE on the target Pi 5 before trusting this number.",
                "Import pi_runtime_config.py: letterbox() the 1280x720 frame (never stretch), then "
                "boxes_to_camera() on the detections.",
                f"Detect strides are {detect_strides()} - use them if you decode raw NCNN head outputs yourself.",
                "Use NCNN on Raspberry Pi 5 (Cortex-A76); set net.opt.num_threads = 4 on 64-bit Raspberry Pi OS. "
                "(A76 has no native FP16 arithmetic: FP16 storage saves memory/bandwidth, not compute.)",
                "ReID is only reliable up to ~10-15 m altitude; above that rely on ByteTrack motion/IoU. "
                "Gate OSNet ReID to new track initialization and occlusion recovery (every ~5 frames).",
                "See range_feasibility for the person pixel size per altitude with your lens.",
            ],
        )
        (run_dir / "deploy_info.json").write_text(json.dumps(info, indent=2))
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"[Export] ERROR on rank 0: {err}", flush=True)
    if ddp:
        dist.broadcast_object_list([err], src=0)
    if err:
        raise RuntimeError(f"[Export] export_detector failed: {err}")


# ====================================================================== DETECTOR PIPELINE
def run_detector_pipeline(device) -> None:
    import torch
    from ultralytics import YOLO

    dist, rank, world = _ddp_rank_world()
    ddp = dist is not None and dist.is_initialized() and world > 1
    folders = download_all()
    data_yaml, has_test, per_source = merge_datasets(folders)

    # 1. TEACHER  [B2] reuse only a checkpoint trained on THIS dataset definition
    sig = teacher_signature(folders)
    teacher_dir = Path(TEACHER_CKPT).parent.parent
    sig_path = teacher_dir / "dataset_signature.json"
    ckpt_exists = bool(TEACHER_CKPT) and Path(TEACHER_CKPT).exists()
    teacher_ready = False
    if ckpt_exists:
        if sig_path.exists() and json.loads(sig_path.read_text()) == sig:
            teacher_ready = True
        elif ALLOW_UNSIGNED_TEACHER and not sig_path.exists():
            # --trust-teacher only accepts a checkpoint with NO dataset signature.
            # A present-but-mismatched signature means the dataset/class definition
            # changed since that checkpoint was trained; never overwrite it silently.
            teacher_ready = True
            if rank == 0 or world <= 1:
                _tmp = sig_path.with_name(f".dataset_signature.{os.getpid()}.tmp")
                _tmp.write_text(json.dumps(sig, indent=2))
                os.replace(_tmp, sig_path)
            print(f"[Teacher] --trust-teacher: accepted unsigned {TEACHER_CKPT} and wrote its dataset signature.")
        else:
            why = "no dataset_signature.json" if not sig_path.exists() else "dataset/class definition changed"
            if sig_path.exists() and ALLOW_UNSIGNED_TEACHER:
                why += " (--trust-teacher only accepts missing signatures; mismatched signature rejected)"
            print(f"\n[Teacher] STALE checkpoint ({why}): {TEACHER_CKPT}\n"
                  f"          It may have been trained on the old class merge. Retraining a fresh teacher "
                  f"(pass --trust-teacher to reuse it instead).")

    teacher = YOLO(TEACHER_CKPT if teacher_ready else TEACHER_WEIGHTS)
    n_params = count_params(teacher.model)
    print(f"\nTeacher {TEACHER_CKPT if teacher_ready else TEACHER_WEIGHTS}: {n_params / 1e6:.1f}M parameters")
    if not (50e6 <= n_params <= 90e6):
        raise SystemExit(f"Teacher must have 50-90M params. Found: {n_params / 1e6:.1f}M.")

    if teacher_ready:
        teacher_pt = Path(TEACHER_CKPT)
        print(f"Found valid trained teacher checkpoint at: {teacher_pt}")
    else:
        # H8: batch must be identical on every rank; DDP splits the global batch itself.
        t_batch = int(os.environ.get("TEACHER_BATCH_OVERRIDE", TEACHER_BATCH))
        t_imgsz = int(os.environ.get("TEACHER_IMGSZ_OVERRIDE", TEACHER_IMGSZ))
        t_cache = choose_cache(0, t_imgsz, mode=DATASET_CACHE,
                               est_decoded_bytes=estimate_decoded_bytes(DATA_DIR / "merged" / "train" / "images"))
        # Resume an interrupted teacher run from last.pt (optimizer/scheduler/EMA restored by
        # Ultralytics) instead of discarding completed epochs. Class merge is unchanged here;
        # only patch regeneration may differ slightly between launches.
        last_pt = teacher_dir / "weights" / "last.pt"
        resume_epoch = -1
        if last_pt.exists():
            try:
                # Low audit: do not unpickle an arbitrary checkpoint just to read metadata.
                # Ultralytics writes args.yaml next to weights/ for exactly this purpose.
                _args_yaml = last_pt.parent.parent / "args.yaml"
                _meta = yaml.safe_load(_args_yaml.read_text()) if _args_yaml.exists() else {}
                _meta = _meta if isinstance(_meta, dict) else {}
                resume_epoch = 0
                _ck_imgsz = _meta.get("imgsz")
                _ck_batch = _meta.get("batch")
                if _ck_imgsz is not None:
                    _ck_imgsz_max = int(max(_ck_imgsz)) if isinstance(_ck_imgsz, (list, tuple)) else int(_ck_imgsz)
                    if _ck_imgsz_max != int(t_imgsz):
                        print(f"[Teacher] REJECTING resume: checkpoint imgsz={_ck_imgsz_max} != current imgsz={t_imgsz}")
                        resume_epoch = -1
                if resume_epoch >= 0 and _ck_batch is not None and int(_ck_batch) != int(t_batch):
                    print(f"[Teacher] WARNING: checkpoint batch={_ck_batch} != current per-rank batch={t_batch}; "
                          f"Ultralytics restores the checkpoint's own batch on resume")
            except Exception as e:
                print(f"[Teacher] could not read checkpoint metadata from {last_pt}: {e}")
                resume_epoch = -1
        if 0 <= resume_epoch < TEACHER_EPOCHS:
            print(f"\n[Teacher] Resuming training from {last_pt} at epoch {resume_epoch + 1} "
                  f"(imgsz={t_imgsz}, batch={t_batch}, cache={t_cache})...")
            resume_model = YOLO(str(last_pt))
            _kw = base_train_args(device, data_yaml, t_imgsz, TEACHER_EPOCHS, t_batch,
                                  TEACHER_PATIENCE, TEACHER_LR0, 15, RUN_NAME_TEACHER,
                                  is_student=False, cache=t_cache)
            _kw["resume"] = str(last_pt)
            safe_train(resume_model.train, **_kw)
            teacher = resume_model
        else:
            print(f"\nTraining TEACHER model at imgsz={t_imgsz} (batch={t_batch}, nbs=64, "
                  f"workers={TEACHER_WORKERS}, cache={t_cache})...")
            safe_train(teacher.train, **base_train_args(
                device, data_yaml, t_imgsz, TEACHER_EPOCHS, t_batch,
                TEACHER_PATIENCE, TEACHER_LR0, 15, RUN_NAME_TEACHER, is_student=False,
                cache=t_cache,
            ))
        teacher_pt = Path(teacher.trainer.best) if Path(teacher.trainer.best).exists() else Path(teacher.trainer.last)
        sig_dir = teacher_pt.parent.parent
        if rank == 0 or world <= 1:
            _tmp = sig_dir / f".dataset_signature.{os.getpid()}.tmp"
            _tmp.write_text(json.dumps(sig, indent=2))
            os.replace(_tmp, sig_dir / "dataset_signature.json")
        print(f"[Teacher] saved dataset signature -> {sig_dir / 'dataset_signature.json'}")
        free_gpu()

    teacher_best = YOLO(str(teacher_pt))
    if EVAL_TEACHER:
        t_res = evaluate_all(
            teacher_pt, "TEACHER", TEACHER_IMGSZ, data_yaml, has_test, per_source,
            val_batch=TEACHER_VAL_BATCH,
        )
    else:
        print("\n[Teacher evaluation skipped: EVAL_TEACHER=False]")
        t_res = {}

    # 2. OFFLINE TWO-ZONE PSEUDO-LABELING
    distill_yaml = build_distill_once(teacher_best, data_yaml, device)
    del teacher_best, teacher
    free_gpu()

    n_train = sum(1 for p in (DATA_DIR / "distill" / "train" / "images").iterdir()
                  if p.suffix.lower() in IMG_EXTS)
    cache_mode = choose_cache(n_train, IMGSZ, mode=DATASET_CACHE,
                              est_decoded_bytes=estimate_decoded_bytes(DATA_DIR / "distill" / "train" / "images"))
    print(f"Student cache mode: {cache_mode} ({n_train} training images)")

    # 3. STUDENT
    if USE_CUSTOM_P2_STUDENT:
        p2_yaml = build_p2_student_yaml()
        student = YOLO(str(p2_yaml))
        log_state_dict_transfer(student.model, STUDENT_WEIGHTS, tag="student")
        student = student.load(STUDENT_WEIGHTS)
        print(f"\nInitialized custom P2{'/P5' if USE_P5_HEAD else ''} small-person student "
              f"from {p2_yaml.name} + {STUDENT_WEIGHTS} (detect strides {detect_strides()})")
    else:
        student = YOLO(STUDENT_WEIGHTS)

    if ENABLE_ONLINE_KD:
        kd_callbacks = build_online_kd_callbacks(teacher_pt)
        for event_name, cb_fn in kd_callbacks.items():
            student.add_callback(event_name, cb_fn)

    guard_state = {"stopped": False, "stop_epoch": None, "reason": ""}
    if ENABLE_OVERFIT_STOP:
        guard_callbacks, guard_state = build_overfit_guard()
        for event_name, cb_fn in guard_callbacks.items():
            student.add_callback(event_name, cb_fn)
        print(f"[Overfit Guard] armed: window={OVERFIT_WINDOW} epochs, active after epoch {OVERFIT_MIN_EPOCHS}")

    # H8: identical global batch on every rank (DDP divides by world_size itself).
    s_batch = int(STUDENT_BATCH)
    # 10% of the schedule before the final mosaic-off phase (15-epoch minimum);
    # aligns with the overfit guard history reset at the same boundary.
    close_mosaic_epochs = max(15, int(EPOCHS * 0.10))
    print(
        f"\nTraining STUDENT at imgsz={IMGSZ} (profile: {DEPLOY_PROFILE}, "
        f"batch={s_batch}, workers={STUDENT_WORKERS}, cache={cache_mode}, close_mosaic={close_mosaic_epochs}, "
        f"Online_KD={ENABLE_ONLINE_KD}, Overfit_Guard={ENABLE_OVERFIT_STOP})..."
    )
    safe_train(student.train, **base_train_args(
        device, distill_yaml, IMGSZ, EPOCHS, s_batch,
        PATIENCE, STUDENT_LR0, close_mosaic_epochs, RUN_NAME_STUDENT,
        is_student=True, cache=cache_mode,
    ))
    student_pt = Path(student.trainer.best) if Path(student.trainer.best).exists() else Path(student.trainer.last)
    del student
    free_gpu()

    # 4. OPTIONAL RECT FINETUNE  (kept only if it actually improves val mAP)
    if guard_state["stopped"] and SKIP_RECT_FT_ON_OVERFIT:
        print(f"\n[Overfit Guard] student stopped early at epoch {guard_state['stop_epoch']} - "
              f"skipping rect fine-tune. Using best checkpoint: {student_pt}")
    elif ENABLE_RECT_FINETUNE and RECT_FINETUNE_EPOCHS > 0:
        print(f"\nRunning {RECT_FINETUNE_EPOCHS}-epoch rectangular 16:9 refinement at {DEPLOY_IMGSZ}...")
        ft_student = YOLO(str(student_pt))
        ft_args = base_train_args(
            device, distill_yaml, DEPLOY_IMGSZ, RECT_FINETUNE_EPOCHS, max(1, s_batch // 2),
            RECT_FINETUNE_EPOCHS, lr0=0.0005, close_mosaic=RECT_FINETUNE_EPOCHS,
            name=f"{RUN_NAME_STUDENT}_rect_ft", is_student=True, cache=cache_mode,
        )
        ft_args.update(dict(mosaic=0.0, mixup=0.0, copy_paste=0.0, rect=True, warmup_epochs=1))
        safe_train(ft_student.train, **ft_args)
        ft_best = Path(ft_student.trainer.best)
        del ft_student
        free_gpu()
        # All ranks join the quick_val_map broadcasts; rank 0 makes the final path
        # choice and broadcasts it (followers may not see the fresh file yet).
        base_map = quick_val_map(student_pt, data_yaml)
        ft_map = quick_val_map(ft_best, data_yaml)
        if ddp:
            choice = [str(student_pt)]
            if rank == 0:
                if ft_map > base_map:
                    choice = [str(ft_best)]
                print(f"[Rect FT] val mAP50-95: before={base_map:.4f}  after={ft_map:.4f}")
                print("[Rect FT] fine-tuned checkpoint is better -> using it." if ft_map > base_map
                      else "[Rect FT] fine-tune did not improve -> keeping the pre-fine-tune checkpoint.")
            dist_choice = [None]
            if rank == 0:
                dist_choice = choice
            dist.broadcast_object_list(dist_choice, src=0)
            student_pt = Path(dist_choice[0])
        else:
            print(f"[Rect FT] val mAP50-95: before={base_map:.4f}  after={ft_map:.4f}")
            if ft_map > base_map:
                student_pt = ft_best
                print("[Rect FT] fine-tuned checkpoint is better -> using it.")
            else:
                print("[Rect FT] fine-tune did not improve -> keeping the pre-fine-tune checkpoint.")

    # 5. EVALUATION
    s_res = evaluate_all(
        student_pt, "STUDENT", DEPLOY_IMGSZ, data_yaml, has_test, per_source,
        val_batch=STUDENT_VAL_BATCH,
    )

    # 6. EXPORT
    export_detector(student_pt, data_yaml, dict(
        student=s_res,
        teacher=t_res,
        overfit_stop=dict(
            stopped=guard_state["stopped"],
            stop_epoch=guard_state["stop_epoch"],
            reason=guard_state["reason"],
        ),
    ))


# ====================================================================== REID PIPELINE
def export_reid_onnx_and_ncnn(model, out_path: Path) -> None:
    import torch

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            f = self.m((x - self.mean) / self.std)
            return torch.nn.functional.normalize(f, dim=1)

    model = model.cpu().eval()
    wrap = Wrap(model).eval()
    h, w = REID_IMGSZ
    dummy = torch.rand(1, 3, h, w)
    kw = dict(
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=13,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrap, dummy, str(out_path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(wrap, dummy, str(out_path), **kw)

    if EXPORT_NCNN:
        try:
            import subprocess
            if shutil.which("pnnx") is None:
                print("[ReID] NCNN export skipped: 'pnnx' not found on PATH "
                      "(pip install pnnx, or download the binary).")
                return
            ts_path = out_path.with_suffix(".pt")
            traced = torch.jit.trace(wrap, dummy)
            traced.save(str(ts_path))
            subprocess.run(
                ["pnnx", str(ts_path), f"inputshape=[1,3,{h},{w}]", "fp16=1"],
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"ReID NCNN model exported (FP16) alongside {out_path.name}")
        except Exception as e:
            print(f"[ReID] NCNN export FAILED: {e}")


def run_reid_pipeline(device) -> None:
    try:
        import torch
        import torchreid
    except ImportError:
        print("\n[ReID] torchreid is not installed - skipping.")
        return

    for src in REID_SOURCES:
        if not (Path(REID_ROOT) / src).exists():
            print(f"\n[ReID] dataset folder not found: {Path(REID_ROOT) / src}\n"
                  f"       Place it manually (e.g. market1501/Market-1501-v15.09.15/) - skipping ReID.")
            return

    assert REID_BATCH >= REID_NUM_INSTANCES * 2, (
        f"REID_BATCH ({REID_BATCH}) must be >= 2 * REID_NUM_INSTANCES ({REID_NUM_INSTANCES})"
    )
    assert REID_BATCH % REID_NUM_INSTANCES == 0, (
        f"REID_BATCH ({REID_BATCH}) must be divisible by REID_NUM_INSTANCES ({REID_NUM_INSTANCES})."
    )

    free_gpu()
    REID_DIR.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available()
    h, w = REID_IMGSZ
    save_dir = BASE_DIR / "runs_reid" / REID_ARCH

    datamanager = torchreid.data.ImageDataManager(
        root=REID_ROOT,
        sources=REID_SOURCES,
        targets=REID_SOURCES[0:1],
        height=h,
        width=w,
        batch_size_train=REID_BATCH,
        batch_size_test=100,
        transforms=["random_flip", "random_crop", "random_erase", "color_jitter"],
        train_sampler="RandomIdentitySampler",
        num_instances=REID_NUM_INSTANCES,
        workers=REID_WORKERS,
        use_gpu=use_gpu,
    )
    try:
        model = torchreid.models.build_model(
            name=REID_ARCH, num_classes=datamanager.num_train_pids, loss="triplet", pretrained=True
        )
    except Exception:
        model = torchreid.models.build_model(
            name=REID_ARCH, num_classes=datamanager.num_train_pids, loss="triplet", pretrained=False
        )
    if use_gpu:
        model = model.cuda()

    optimizer = torchreid.optim.build_optimizer(model, optim="adam", lr=REID_LR)
    scheduler = torchreid.optim.build_lr_scheduler(optimizer, lr_scheduler="cosine", max_epoch=REID_EPOCHS)
    engine = torchreid.engine.ImageTripletEngine(
        datamanager,
        model,
        optimizer=optimizer,
        margin=0.3,
        weight_t=1.0,
        weight_x=1.0,
        scheduler=scheduler,
        use_gpu=use_gpu,
        label_smooth=True,
    )
    engine.run(
        save_dir=str(save_dir),
        max_epoch=REID_EPOCHS,
        eval_freq=10,
        print_freq=50,
        fixbase_epoch=REID_FIXBASE_EPOCHS,
        open_layers=["classifier"],
        dist_metric="cosine",
        normalize_feature=True,
        test_only=False,
    )

    ckpt_dir = save_dir / "model"
    ckpt = ckpt_dir / "model-best.pth.tar"
    if not ckpt.exists():
        ckpt = sorted(ckpt_dir.glob("model.pth.tar-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))[-1]
    # TorchReID checkpoints only contain tensors/primitives; never allow arbitrary
    # pickle code execution from a weights file.
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    sd = {k.replace("module.", "", 1): v for k, v in state.get("state_dict", state).items()}
    model.cpu().load_state_dict(sd, strict=False)

    tag = f"{REID_ARCH}_{'_'.join(REID_SOURCES)}"
    onnx_path = REID_DIR / f"{tag}.onnx"
    export_reid_onnx_and_ncnn(model, onnx_path)
    print("ReID ONNX exported to:", onnx_path)


# ====================================================================== MAIN
def run_smoke_check(device) -> None:
    """--dry-run: validate wiring in a few steps without training.

    Checks class maps, merged splits (if already built), P2 student forward/backward
    at the deployed rect shape with channels_last, KD head/hook pairing, ONNX export
    candidate counts, and the KD loss-scale formula.
    """
    import torch
    from ultralytics import YOLO

    print("\n===== DRY RUN: smoke checks (no training) =====")
    failures = []

    def check(name, fn):
        try:
            detail = fn()
            print(f"[dry-run] PASS {name}" + (f": {detail}" if detail else ""))
        except Exception as e:
            failures.append(name)
            print(f"[dry-run] FAIL {name}: {e}")

    def _class_maps():
        folders = {}
        for d in DATASETS:
            loc = DATA_DIR / "raw" / d["tag"]
            if (loc / "data.yaml").exists():
                folders[d["tag"]] = loc
        for i, extra in enumerate(EXTRA_DATASETS):
            p = Path(extra).expanduser()
            if (p / "data.yaml").exists():
                folders[f"extra_{i}_{p.name}"] = p
        if not folders:
            raise RuntimeError(f"no dataset with data.yaml under {DATA_DIR / 'raw'}")
        unified, maps = build_class_maps(folders)
        if not any(maps.values()):
            raise RuntimeError("no dataset maps a person-like class")
        return f"unified={unified}, sources={ {t: len(m) for t, m in maps.items()} }"

    def _merged_splits():
        y = DATA_DIR / "merged" / "data_merged.yaml"
        if not y.exists():
            return "merged dataset not built yet - skipped (built on the first real run)"
        cfg = yaml.safe_load(y.read_text())
        base = Path(cfg["path"])
        for key in ("train", "val"):
            rel = cfg.get(key)
            if rel is None:
                raise RuntimeError(f"{y.name} has no '{key}' entry")
            p = Path(rel) if Path(rel).is_absolute() else base / rel
            if not p.exists():
                raise RuntimeError(f"{key} images missing: {p}")
        return str(y)

    def _p2_fw_bw():
        y = build_p2_student_yaml()
        model = YOLO(str(y)).model.to(device if torch.cuda.is_available() else "cpu")
        H, W = DEPLOY_IMGSZ
        x = torch.zeros(2, 3, H, W, device=next(model.parameters()).device)
        x = x.contiguous(memory_format=torch.channels_last)
        model.train()
        out = model(x)
        head = out[1] if isinstance(out, tuple) else out
        maps = _head_to_scale_maps(head, strict=True)
        if not maps:
            raise RuntimeError("Detect head produced no scale maps")
        loss = sum(m.float().pow(2).mean() for m in maps)
        loss.backward()
        n_grad = sum(1 for p in model.parameters() if p.grad is not None)
        model.zero_grad(set_to_none=True)
        return f"input {tuple(x.shape[2:])} rect+channels_last, {len(maps)} head scales, {n_grad} params with grads"

    def _kd_pairing():
        s = YOLO(str(build_p2_student_yaml())).model
        t = YOLO(TEACHER_CKPT if Path(TEACHER_CKPT).exists() else TEACHER_WEIGHTS).model
        dev = next(s.parameters()).device
        pairs, _meta = detect_kd_layer_pairs(s, t, kd_scale=1.0, verbose=False)
        if not pairs:
            raise RuntimeError("no KD layer pairs detected")
        s_ch, t_ch = _probe_kd_channels(s, t, pairs, dev, DEPLOY_IMGSZ, 1.0)
        if not s_ch or any(c is None for c in list(s_ch) + list(t_ch)):
            raise RuntimeError(f"channel probe incomplete: student={s_ch} teacher={t_ch}")
        return f"{len(pairs)} pairs, first channels s={s_ch[0]} t={t_ch[0]}"

    def _onnx_candidates():
        n = expected_candidates()
        if n <= 0:
            raise RuntimeError("expected_candidates() returned 0")
        info = letterbox_info()
        return f"{n} candidates at {DEPLOY_IMGSZ}, zero_padding={info['zero_padding']}"

    def _kd_scale():
        assert kd_scale_factor(4, 1) == 4.0
        assert kd_scale_factor(4, 2) == 8.0
        assert kd_scale_factor(16, 4) == 64.0
        assert kd_scale_factor(0, 3) == 0.0
        return "kd_scale_factor(batch, every_n) = batch * every_n"

    check("class maps", _class_maps)
    check("merged splits", _merged_splits)
    check("P2 student forward/backward", _p2_fw_bw)
    check("KD hook pairing", _kd_pairing)
    check("ONNX candidate count", _onnx_candidates)
    check("KD loss scaling", _kd_scale)

    print("===== DRY RUN " + ("FAILED: " + ", ".join(failures) if failures else "PASSED") + " =====")
    if failures:
        raise SystemExit(1)


def main():
    import torch
    H, W = DEPLOY_IMGSZ
    assert H % 32 == 0 and W % 32 == 0, f"Dimensions ({H}, {W}) must be multiples of 32"
    assert CAMERA_MODE in ("oblique", "nadir"), "CAMERA_MODE must be 'oblique' or 'nadir'"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DETECTOR_DIR.mkdir(parents=True, exist_ok=True)
    REID_DIR.mkdir(parents=True, exist_ok=True)

    if not CAMERA_MODE_EXPLICIT:                                           # [B1]
        print("\n" + "!" * 78 +
              f"\n[!] --camera-mode not given: assuming '{CAMERA_MODE}' (vertical flip "
              f"{'enabled' if CAMERA_MODE == 'nadir' else 'disabled'})."
              "\n    For a 90 deg dead-down drone camera keep the default 'nadir' (flipud is applied)."
              "\n" + "!" * 78)

    print(f"Target Resolution Profile: '{DEPLOY_PROFILE}' -> {DEPLOY_IMGSZ}")
    print(f"Expected FLOPs           : {RESOLUTION_PROFILES[DEPLOY_PROFILE]['flops']}")
    print(f"Expected Pi 5 Performance: {RESOLUTION_PROFILES[DEPLOY_PROFILE]['pi5_fps']}  (ESTIMATE - benchmark on target)")
    print(f"Student batch            : {STUDENT_BATCH}  (workers {STUDENT_WORKERS})")
    _teacher_batch_display = int(os.environ.get("TEACHER_BATCH_OVERRIDE", TEACHER_BATCH))
    print(f"Teacher batch            : {_teacher_batch_display}  (workers {TEACHER_WORKERS}, run: {RUN_NAME_TEACHER})")
    print(f"Detect strides           : {detect_strides()}")
    print(f"Camera mode / HFOV       : {CAMERA_MODE} (flipud={FLIP_UD}) / {CAMERA_HFOV_DEG:g} deg")
    print(f"Online KD Enabled        : {ENABLE_ONLINE_KD} (teacher input {KD_TEACHER_IMGSZ}px, "
          f"every {KD_EVERY_N_BATCHES} batch(es))")
    print(f"SAHI Patch Slicing       : {ENABLE_SAHI_SLICING} (zoom x{SLICE_ZOOM:g})")
    print(f"Overfit Guard            : {ENABLE_OVERFIT_STOP} (window={OVERFIT_WINDOW} epochs)")
    print(f"Kept class names         : {sorted(KEEP_NAMES)}")
    if EXTRA_DATASETS:
        print(f"Extra Datasets           : {len(EXTRA_DATASETS)} registered")
        for i, p in enumerate(EXTRA_DATASETS):
            print(f"    [{i}] {p}")

    range_feasibility(verbose=True)                                        # [L3]

    # [E8] DDP multi-GPU / multi-node support: under torchrun each rank gets its GPU via LOCAL_RANK
    device = int(os.environ.get("LOCAL_RANK", 0)) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        os.environ.setdefault("NCCL_DEBUG", "INFO")
        os.environ.setdefault("NCCL_TIMEOUT", "30m")
    if RUN_DETECTOR:
        if DRY_RUN:
            run_smoke_check(device)
        else:
            run_detector_pipeline(device)
    if RUN_REID and not DRY_RUN:
        run_reid_pipeline(device)


if __name__ == "__main__":
    main()
