# Student — YOLO11n-P2 @ max_range (Run 1)

- **Run:** `yolo11n_person_student_max_range`
- **Profile:** max_range, 576x1024 rect
- **Trained on:** nm-ubuntu (local NIDAR training PC)
- **Start (local):** 2026-12-21 13:15 · **End (local):** 2026-12-22 08:37
- **Epochs:** 200/200

## Final metrics (merged val, epoch 200 = best)

| Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0.597 | 0.387 | 0.422 | 0.194 |

Teacher reference (YOLO11x v2 ep39): P 0.750 · R 0.576 · mAP50 0.642 · mAP50-95 0.329.

Verdict: no overfit (best == final); recall is the weak axis; not production-grade yet.

## Files
- `weights/best.pt` (== final epoch), `weights/last.pt`, `weights/kd_aligner.pt` (KD aligner state)
- `results.csv`, `args.yaml`, `run_summary.json`
- `export/ncnn/` NCNN deployment model, `export/person_yolo11n_576x1024_max_range.onnx`, `export/pi_runtime_config.py` (validated), `export/deploy_info.json`
