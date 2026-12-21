# Results

## Reference teacher — `yolo11x_person_teacher_v2` (best checkpoint)

Best epoch **39** of 66 recorded (`results.csv`, counted on disk 2026-12-21):

| Metric | Best (ep 39) | Last recorded (ep 66) |
|---|---|---|
| Precision | 0.750 | 0.858 |
| Recall | 0.576 | 0.402 |
| mAP50 | 0.642 | 0.448 |
| mAP50-95 | 0.329 | 0.247 |

Epoch 1 of this run contains `nan` val losses (resume artefact) — ignore it.
The shape after epoch ~39 is the classic overfit signature the pipeline docs
call out: precision keeps rising while **recall collapses**. The best/fitness
checkpoint (epoch 39) is the teacher used for pseudo-labelling/KD.

Per-split teacher numbers from the Dec-2026 reference run (repo README):

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation (merged) | 0.746 | 0.576 | 0.638 | 0.327 |
| Test (merged) | 0.733 | 0.545 | 0.614 | 0.290 |
| Test · insan (ground) | 0.832 | 0.751 | 0.842 | 0.496 |
| Test · sard (ground) | 0.736 | 0.701 | 0.755 | 0.406 |
| Test · visdrone (aerial) | 0.713 | 0.504 | 0.575 | 0.254 |

Recall is the weak axis (tiny/distant aerial persons); precision runs ahead,
so the deployment confidence threshold trades the two.

> ⚠️ **Superseded run — do not cite:** `yolo11x_person_teacher` (100 epochs,
> best epoch 85 mAP50 0.915) was trained under the old buggy class merge
> (noted in `advance_training.py`) on a different/older data path. Its val
> numbers are not comparable to v2 and it is kept only for reference.

## Student — `yolo11n_person_student_max_range` (live snapshot)

Snapshot from `results.csv` on 2026-12-21 (~16:00 host time, epoch 27/200,
run still training — expect these to move):

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 1 | 0.275 | 0.222 | 0.154 | 0.051 |
| 27 (latest) | 0.421 | 0.275 | 0.269 | 0.114 |

Config: custom P2 YAML, rect 1024 px, batch 16, workers 0, cache off,
SGD lr 0.01 cosine, `flipud 0.5`, no mosaic/mixup/cutmix/copy-paste (aerial
appropriate), online KD with aligner checkpoint. The
`yolo11n_person_student_balanced` run has weights but **no metrics recorded**
(no `results.csv`) — treat as incomplete.

Historical context: the KD-guard DDP attempt's epoch-1 master eval logged
P 0.276 · R 0.245 · mAP50 0.152 · mAP50-95 0.048 — the max_range run's epoch 1
(0.275/0.222/0.154/0.051) is consistent with that baseline, now improving epoch
over epoch.

## Legacy custom trainer (`output/`)

74 epochs recorded; best epoch 34 val_loss **2.360** vs latest (74) 2.369 —
essentially flat after epoch 34. Input 480×864, ECA+P2, strides 4/8/16/32.

## Verification evidence (2026-12-21, `docs/CHANGES_2026-12-20_cluster_sync.md` §8)

- `advance_training.py --dry-run --yes` → exit 0 (`DRY RUN PASSED`): class
  maps, merged splits, P2 forward/backward at 576×1024 rect + channels_last,
  KD hook pairing, ONNX candidate count 48,960, `kd_scale_factor` checks.
- Isolated export round-trip → exit 0: ONNX `(1,3,576,1024) → (1,5,48960)`
  parity OK; NCNN `output=out0` `[5,48960]`; Pi runtime-config check OK.
- 3-rank DDP smoke (6-image toy set): config symmetry identical across
  ranks, epoch barriers + distributed validation completed, `final_eval`
  strip race fixed, multi-rank export OK, injected export failure propagated
  to followers — `ALL_OK`, exit 0 on all ranks.
- `scripts/preflight_cluster.sh` → `ALL CHECKS PASSED` (86 packages parity,
  231/231 Ultralytics files identical, driver parity across nodes).
- Distributed startup validation: 274 batches/rank vs 820 full-set, merged
  via `gather_stats()` to exactly 3,279 images / 21,255 instances, mAP50 0.638.

## Open measurement items

- Full-epoch 3-node re-test after the dataset-mirroring fix (prior attempts
  died at the epoch tail).
- Pi 5 FPS figures in code are estimates — on-device benchmarks pending
  (`jetson_nano/bench_nano.py` is the edge-bench harness pattern).
- One sync-report anomaly in the current log segment: all ranks agree on
  dataset/batches (22,770 / 1,518) but optimizer-step counts differ
  (12,418 vs 12,038) → flagged `WARNING ranks DISAGREE`. Under investigation;
  see [Troubleshooting](Troubleshooting.md).
