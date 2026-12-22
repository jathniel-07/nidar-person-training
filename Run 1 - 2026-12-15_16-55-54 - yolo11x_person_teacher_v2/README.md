# Run 1 — YOLO11x Person Teacher v2 (best epoch 39)

- **Run:** `yolo11x_person_teacher_v2`
- **Trained on:** nm-ubuntu (local NIDAR training PC, source of truth)
- **Best checkpoint timestamp (local):** 2026-12-15 16:55:54 (`weights/best.pt`)
- **Last recorded checkpoint timestamp (local):** 2026-12-16 10:16:57 (`weights/last.pt`, epoch 66)

## Recommended checkpoint
Use **`weights/best.pt` (epoch 39)**. Training after epoch 39 overfits (precision rises, recall/mAP fall).

| Checkpoint | Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| **best.pt (recommended)** | 39 | 0.750 | 0.576 | 0.642 | 0.329 |
| last.pt (overfit) | 66 | 0.858 | 0.402 | 0.448 | 0.247 |

## Files
- `weights/best.pt` — recommended teacher checkpoint (570 MB, tracked via Git LFS / release asset as noted below)
- `weights/last.pt` — last recorded checkpoint (overfit)
- `args.yaml`, `results.csv`, `dataset_signature.json`, training plots

## Notes
- Dataset signature v3 (person-like classes unified to `person`: human/insan/pedestrian/people/person; sources insan/sard/visdrone).
- The earlier `yolo11x_person_teacher` run is superseded (buggy class merge) — do not use it.

## Student run (same Run 1)
- `student - 2026-12-21_13-15 to 2026-12-22_08-37 - yolo11n_person_student_max_range/` - YOLO11n-P2 max_range, 200 epochs (2026-12-21 13:15 to 2026-12-22 08:37). Final: P 0.597 / R 0.387 / mAP50 0.422 / mAP50-95 0.194. Includes weights, ONNX, NCNN and validated Pi runtime config.
