# Architecture

## Goal

Detect people who may occupy only **7–70 pixels** in a drone frame
(5–45 m altitude) in real time on a **Raspberry Pi 5**. Strategy:
teacher–student distillation.

```mermaid
flowchart LR
    A[Roboflow: insan · sard · visdrone] --> B[Merge + unify to person<br/>+ SAHI zoom patches]
    B --> C[Teacher YOLO11x @1280<br/>teacher_v2]
    C --> D[Teacher eval<br/>val / test / per-source]
    D --> E[Pseudo-label build<br/>GT + teacher boxes = distill set]
    E --> F[Student YOLO11n-P2<br/>online KD + overfit guard]
    F --> G[Rect fine-tune<br/>kept only if mAP improves]
    G --> H[Eval + Export<br/>ONNX / NCNN / Pi config]
```

All detection stages run sequentially in one process
(`run_detector_pipeline` in `advance_training.py`). A separate ReID stage
(`run_reid_pipeline`, OSNet triplet) exists in the same script and is disabled
by default in most runs.

## Components

| File | Role |
|---|---|
| `advance_training.py` | Whole pipeline: config, datasets, teacher, pseudo-labelling, KD callbacks, student, rect fine-tune, eval, export (~3,803 lines locally) |
| `cluster_launch.py` | DDP wrapper: patches installed Ultralytics on disk, reuses process group across stages, `no_sync` patch, `final_eval` strip-race patch, starts dashboard in-process |
| `worker_launch.py` | Per-rank entrypoint on every node: batch/KD overrides, local distill mirroring, distributed validation, epoch barriers, file-based rank-sync reports |
| `training_dashboard.py` | Zero-dependency HTTP dashboard (:8766): pipeline stages, progress, GPU/cluster status, log tail, stale-run protection |
| `gpu_agent.py` | Tiny GPU-stats HTTP agent on workers (:8767) |
| `cloudflare_proxy.py` | Optional password proxy for publishing the dashboard |
| `guardian/` | `master_validator.py` (offline per-epoch student eval on master), `local_ai_guardian.py` (LLM supervisor), `stall_faulthandler_capture.py`, `make_debug_doc.py` |
| `jetson_nano/` | Jetson Nano train/bench variant (`train_nano.py`, `bench_nano.py`) |
| `converters/` | Export helpers: pt→ONNX/NCNN, ONNX→NCNN, OSNet↔ONNX, geo-tag, YOLO→ReID |
| `configs/` (GitHub) / `person_models/` (local) | `yolo11n_p2_person.yaml` student architecture |

## The P2 student

Standard YOLO11n detects at strides 8/16/32 (P3/P4/P5) — too coarse for
7-pixel people. The student YAML adds a **stride-4 (P2) head**:

- `Detect` inputs are layers **19, 22, 25, 28** (P2/P3/P4/P5) instead of the
  usual last three.
- Backbone: Conv×2 → C3k2 stack with SPPF + C2PSA (YOLO11n widths,
  depth/width multipliers from `scales.n = [0.5, 0.25, 1024]`, `nc: 1`).
- Verified by a Dec-21 dry run: P2 forward/backward at 576×1024 rect +
  channels_last passes.

## Knowledge distillation (two channels)

1. **Offline pseudo-labelling** — teacher inference with TTA over every train
   image; size-dependent confidence thresholds; plausibility checks
   (`is_valid_pseudo_box`); boxes duplicating ground truth (IoU ≥ threshold)
   are dropped. Output: `datasets/distill` (GT + accepted teacher boxes).
2. **Online KD** — during student training the frozen teacher provides
   targets via callbacks: **CWD feature alignment** through a learned aligner
   checkpoint (`weights/kd_aligner.pt`, saved/loaded per run) plus
   logit/DFL distillation. A CUDA-OOM guard wraps the KD loss: on OOM, KD is
   disabled for that step and training continues on GT loss (this guard is
   what fixed the epoch-tail desync class ERR-10).

Teacher reuse is gated by **`dataset_signature.json`** — a hash of the
class-map/dataset definition stored next to the teacher checkpoint. A teacher
is only reused if the signature matches (or `--trust-teacher` is passed).

## Resolution profiles (`DEPLOY_PROFILE`, default `max_range`)

FPS figures are **estimates in the code**, not measurements — benchmark on
the Pi 5 before trusting them.

| Profile | imgsz (H×W) | Default student batch | Est. Pi 5 FPS |
|---|---|---|---|
| `ultra_fast` | 288×512 | 16 | ~18–27 |
| `optimal_edge` | 320×576 | 12 | ~12–18 |
| `balanced` | 384×672 | 8 | ~9–13 |
| `high_accuracy` | 480×832 | 6 | ~5–8 |
| `max_range` | 576×1024 | 4 | ~3–5 |

`max_range` targets 0–45 m nadir and needs tracker interpolation at the
assumed 15 m/s cruise speed.

## Export contract (verified 2026-12-21)

Isolated round-trip passed: ONNX input `(1,3,576,1024)` → output
`(1,5,48960)` (parity OK), NCNN runs with `output=out0` shape `[5,48960]`,
generated `pi_runtime_config.py` validated, `deploy_info.json` written.
Export runs **rank-0-only** in DDP, with the result/error broadcast to
followers so ranks cannot race ahead or hang (see
[Cluster and Operations](Cluster-and-Operations.md)).
