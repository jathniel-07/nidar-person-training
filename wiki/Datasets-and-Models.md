# Datasets and Models

All counts below were **counted directly from the label/image trees** on
`nm-ubuntu` on 2026-12-21 (not copied from docs). Datasets and weights are
**not in the GitHub repo** — only code, configs and docs are.

## Sources and class unification

Roboflow projects `insan`, `sard`, `visdrone`, auto-downloaded to
`datasets/raw/<tag>/` (needs `ROBOFLOW_API_KEY`), plus optional
`EXTRA_DATASETS` local folders. Person-like classes are unified to a single
class `0: person`. The teacher-v2 dataset signature records:

```json
{ "version": 3,
  "keep_names": ["human", "insan", "pedestrian", "people", "person"],
  "datasets": {
    "insan": ["human"],
    "sard": ["human"],
    "visdrone": ["pedestrian", "people"] } }
```

## Merged dataset (counted 2026-12-21)

| Split | Images | Boxes | Empty labels |
|---|---|---|---|
| train | 22,770 | 174,339 | 3,223 |
| valid | 3,279 | 21,256 | 800 |
| test | 2,069 | 19,855 | 463 |

Per-source test lists (`test_*.txt`): insan 636 · sard 570 · visdrone 863
(= 2,069). YAMLs: `data_merged.yaml` (single class `person`, absolute `path`
to `datasets/merged`) plus per-source test YAMLs.

## Distill dataset

`datasets/distill` mirrors the 22,770 train images with GT boxes **plus**
accepted teacher pseudo-boxes. Each training node also keeps a **local NVMe
copy** (`~/nidar_local/distill`, same 22,770 images) selected via a per-rank
local YAML (`data_distill_local.yaml`) — reading JPEGs over sshfs starved the
dataloaders. Copies must be mirrored **exactly** (`rsync -a --delete`);
equal file counts can hide different file sets, which caused an epoch-tail
DDP desync (see [Troubleshooting](Troubleshooting.md), ERR-10 follow-up).

## Runs found on disk (`runs_person/`)

| Run | Config | State at examination |
|---|---|---|
| `yolo11x_person_teacher` | YOLO11x, 1280 px, batch 8, AdamW lr 5e-4, 100 epochs | **Superseded.** Code comment: trained on the buggy class merge; left untouched for reference. High val numbers (best epoch 85: P 0.924 · R 0.836 · mAP50 0.915) are **not comparable** to v2. |
| `yolo11x_person_teacher_v2` | Resume-based, batch 4, 1280 px, target 150 epochs | **Reference teacher.** 66 epochs recorded; best epoch 39 (see [Results](Results.md)); `best.pt`/`last.pt` ≈ 570 MB each (optimizer state included). |
| `yolo11n_person_student_balanced` | Plain `yolo11n.pt`, 672 px, batch 16, 200 planned | **Incomplete:** weights exist (≈11.4 MB) but **no `results.csv`** — no recorded metrics. |
| `yolo11n_person_student_max_range` | Custom P2 YAML, 1024 px rect, batch 16, workers 0, SGD lr 0.01 cos, flipud 0.5, no mosaic/mixup/copy-paste | **Live at examination:** epoch 27/200, `kd_aligner.pt` present, snapshots kept. |

Note the student runs use **larger batches than the per-profile defaults**
(e.g. `max_range` default 4) via launch overrides — see `args.yaml` in each
run folder for the exact resolved config.

## Legacy custom trainer (`output/`)

An earlier standalone (non-Ultralytics) training track, still on disk:

- `training_history.csv`: 74 epochs, best epoch 34 (val_loss 2.360),
  latest epoch 74 (val_loss 2.369).
- `best_model.pt` / `latest_model.pt` ≈ 1.12 MB each; input 480×864,
  strides [4, 8, 16, 32], ECA + P2 enabled (`best_meta.json`).

## Local-only artifacts (not in repo)

| Item | Notes |
|---|---|
| `yolo11n.pt` (5.6 MB), `yolo11x.pt` (≈114 MB), `weights/yolo26n.pt` | Pretrained bases downloaded locally |
| `runs/detect/val-*` (~340 folders) | Validation output spam from repeated evals — safe to prune, not results |
| `NIDAR/` venv | Python 3.14 venv (`bin/python`), PyTorch/Ultralytics environment |
| `converters/` | pt↔ONNX↔NCNN, OSNet, geotag helpers (local tree; some exist on GitHub under repo root history) |
| `jetson_nano/` | Nano-specific train/bench scripts + README rationale |
