# Training Pipeline

Single entry point: `advance_training.py` (launched via `worker_launch.py` /
`cluster_launch.py`). CLI flags: `--profile`, `--keep-names`, `--yes`
(plus `--dry-run` in the current local tree). Paths derive from `__file__`,
so every node must see the project at the **identical absolute path**.

## Stages

| # | Stage | What happens | Key guards |
|---|---|---|---|
| 0 | Download + merge | Roboflow `insan`, `sard`, `visdrone` → `datasets/raw/<tag>` (rank 0 only); person-like classes unified to class 0 `person`; hardlinked `datasets/merged/{train,valid,test}` + per-source test YAMLs | Rank 0 owns all writes; others wait for merged YAML / run token (stable-mtime + token handshake) |
| 0b | SAHI patches | Extra zoomed slices (`generate_sahi_patches`) so tiny persons become trainable | Rank 0 only |
| 1 | Teacher training | YOLO11x (asserts 50–90M params) at 1280 px, resumes from `last.pt` rejecting mismatched `imgsz` | `dataset_signature.json` gates reuse |
| 2 | Teacher evaluation | Merged val + test + per-source P/R/mAP | Rank-0 standalone val forces full-set loader |
| 3 | Pseudo-labelling | Teacher + TTA per train image → `datasets/distill` (GT + accepted boxes) | `build_distill_once`: rank 0 builds, `.build_done` marker; reuse only if marker newer than teacher + label count matches |
| 4 | Student training | YOLO11n-P2 at profile resolution, online KD + overfit guard, local distill copy per node | Config-symmetry gate all-gathers 32 keys across ranks and aborts on mismatch |
| 5 | Rect fine-tune | Rectangular pass; kept only if mAP improves | — |
| 6 | Student evaluation | Full-set val on rank 0; sharded distributed val optionally on all ranks | Epoch barriers before/after val |
| 7 | Export | ONNX + NCNN + `pi_runtime_config.py` into `person_models/detector/` | Rank-0-only; checks raise on failure; status broadcast to followers |

Class unification keeps names matching `KEEP_NAMES`
(`person, people, pedestrian, human, insan`, plus `--keep-names` extras) and
maps them all to class 0. Unknown names prompt unless `--yes` is passed.

## Launching

```bash
# 3-node cluster (master rank 0 first, then workers over SSH)
bash ~/nidar_launch_cluster.sh        # sources ~/nidar_master_cfg/cluster.env

# Solo single-GPU fallback (world_size=1, batch 8, KD guarded)
bash ~/nidar_launch_solo.sh

# Preflight before any cluster (re)launch — package/driver/network parity
bash scripts/preflight_cluster.sh

# Dashboard (standalone, port 8766)
python training_dashboard.py --host 0.0.0.0 --port 8766

# GPU agent on workers (port 8767)
python gpu_agent.py --host 0.0.0.0 --port 8767

# Smoke checks
python advance_training.py --dry-run --yes
python _cluster_smoke.py              # 3-rank smoke harness (local tree)
```

The cluster launcher writes a banner
(`===== NIDAR CLUSTER LAUNCH <timestamp> =====`) into the append-only logs;
the dashboard slices "current run" at that marker so stale runs never leak
into the progress cards. Rank-0 processes log to `single_train.log`, workers
to their own logs, and everyone appends to the shared
`output/training.log`.

## Important environment variables

| Variable | Meaning |
|---|---|
| `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT` | DDP topology (TCPStore rendezvous) |
| `DEPLOY_PROFILE` | Resolution profile (default `max_range`) |
| `STUDENT_BATCH_OVERRIDE`, `TEACHER_BATCH_OVERRIDE`, `TEACHER_IMGSZ_OVERRIDE` | Per-launch batch/size overrides |
| `KD_EVERY_OVERRIDE`, `KD_TEACHER_CHUNK_OVERRIDE`, `DISABLE_KD` | KD cadence / chunking / kill-switch |
| `DATASET_CACHE` | `off` in cluster config (disk-streaming local copies) |
| `CLUSTER_ALL_RANK_VAL`, `CLUSTER_EPOCH_BARRIER` | Distributed val + barriers (default on in 3-node config) |
| `CLUSTER_DISABLE_NO_SYNC_PATCH` | Set `1` to disable the grad no-sync patch |
| `NCCL_TIMEOUT_S` | Watchdog timeout (3600 s in cluster config) |
| `ROBOFLOW_API_KEY`, `EXTRA_DATASETS` | Dataset download credentials / extra local sources |
| `TEACHER_WEIGHTS`, `STUDENT_WEIGHTS` | Checkpoint path overrides |

Canonical topology/knobs live in `~/nidar_master_cfg/cluster.env` on the
master (see [Cluster and Operations](Cluster-and-Operations.md)). Never commit
real credentials to the repo — `.env.example` on GitHub documents the names
only.

## Resume behaviour

- Teacher resumes from `runs_person/yolo11x_person_teacher_v2/weights/last.pt`
  if the dataset signature matches (or `--trust-teacher`).
- Student runs are named `yolo11n_person_student_<profile>` under
  `runs_person/`; the legacy custom trainer output lives separately in
  `output/` (see [Datasets and Models](Datasets-and-Models.md)).
