# NIDAR Person Detection — Training Wiki

End-to-end documentation for the NIDAR tiny-person drone detector: a
**YOLO11x teacher → YOLO11n-P2 student** knowledge-distillation pipeline that
targets real-time person detection from a drone flying at 5–45 m, deployed on a
Raspberry Pi 5 (ONNX/NCNN).

> **Snapshot date: 21 December 2026.** This wiki was written from a direct
> examination of the training hosts (`nm-ubuntu` and `jaths-linux`) on that
> date. Training was **live during the examination**, so epoch/metric figures
> marked "snapshot" will keep moving.
>
> **Code-version caveat:** the **only updated training files are on this PC**
> (`nm-ubuntu`, `~/nidar_project`, `advance_training.py` ≈ 3,803 lines). The
> `jaths-linux` clone and GitHub `main` (≈ 2,685 lines, last pushed 19 Dec
> 2026) are **stale** and are not a source of truth. Where they differ, this
> wiki describes the local 21-Dec state and flags the drift. The in-repo docs
> (`docs/ARCHITECTURE_AND_GLOSSARY.md`, `PIPELINE_AND_SETUP.md`,
> `ERROR_LOG.md`, `CHANGES_2026-12-20_cluster_sync.md`, as updated locally)
> are the deep reference.

## Wiki map

| Page | Contents |
|---|---|
| [Architecture](Architecture.md) | System design, pipeline flow, P2 student, KD, deployment profiles, export |
| [Training Pipeline](Training-Pipeline.md) | Stage-by-stage runbook, launch commands, environment variables |
| [Datasets and Models](Datasets-and-Models.md) | Dataset sources/counts, distill set, every run/checkpoint found on disk |
| [Results](Results.md) | Teacher/student metrics, verification evidence, how to read them |
| [Cluster and Operations](Cluster-and-Operations.md) | Node topology, sshfs/local-copy rules, dashboard, guardian, benchmarks |
| [Troubleshooting](Troubleshooting.md) | Error log summary (ERR-01…18), current open issues, first checks |

## At a glance

| Item | Value (examined 2026-12-21) |
|---|---|
| Task | Single-class (`person`) tiny-person detection, aerial + ground sources |
| Teacher | YOLO11x (~57M params), 1280 px, run `yolo11x_person_teacher_v2` |
| Student | Custom YOLO11n-P2 (stride-4 head added), default profile `max_range` 576×1024 |
| Distillation | Offline pseudo-labelling (teacher + TTA) **and** online KD (CWD aligner + logit/DFL) |
| Dataset | merged + distill: 22,770 train / 3,279 valid / 2,069 test images |
| Deployment | ONNX + NCNN export with generated `pi_runtime_config.py` for Pi 5 |
| Cluster | Evolved 2-node → 3-node RTX 4070 DDP (NCCL over GbE); solo fallback exists |
| Stack | Python 3.14.4 · PyTorch 2.14.0+cu130 · Ultralytics 8.4.183 · NCCL 2.30.7 |

## Live snapshot at examination time

- `worker_launch.py --yes --trust-teacher` running on `nm-ubuntu` (RTX 4070)
  since 13:15, dashboard on `:8766`.
- Active run: `yolo11n_person_student_max_range`, epoch 27/200 recorded —
  P 0.421 · R 0.275 · mAP50 0.269 · mAP50-95 0.114 (still improving; see
  [Results](Results.md)).
- `jaths-linux` (RTX 5050) holds a **stale** GitHub clone (19 Dec) and was
  used only as the publish host (`gh` auth) for this wiki — the updated
  training files live solely on this PC (`nm-ubuntu`).

## How to use this wiki

1. New to the project → [Architecture](Architecture.md), then
   [Training Pipeline](Training-Pipeline.md).
2. Reproducing a run → [Training Pipeline](Training-Pipeline.md) +
   `cluster.env` knobs in [Cluster and Operations](Cluster-and-Operations.md).
3. Something broke → [Troubleshooting](Troubleshooting.md) first; it maps every
   known error ID to its root cause.
4. Citing numbers → [Results](Results.md). Note the warning there about the
   superseded pre-v2 teacher.
