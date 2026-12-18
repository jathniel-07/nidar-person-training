# NIDAR Person Detection — Teacher–Student Training Pipeline

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0%2Bcu130-EE4C2C.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-111111.svg)](https://github.com/ultralytics/ultralytics)
[![NCCL DDP](https://img.shields.io/badge/DDP-NCCL%202-node-3776AB.svg)](#two-node-ddp-cluster)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete, production-used pipeline for training a **tiny-person detector for drone
imagery** on a Raspberry Pi 5, using **teacher–student knowledge distillation**:

1. **Teacher** — YOLO11x trained at 1280 px on a merged person dataset
   (ground-level + aerial sources, single `person` class).
2. **Pseudo-labelling** — the teacher densely labels every training image
   (TTA, two-zone confidence), merged with ground truth.
3. **Student** — a custom **YOLO11n-P2** (stride-4 small-person head + P5) trained at the
   deployment resolution with **online knowledge distillation** from the frozen teacher
   (CWD feature alignment + logit/DFL distillation), an overfitting guard, and an
   optional rectangular fine-tune.
4. **Export** — best checkpoint exported to ONNX + NCNN for the Pi 5, with a generated
   runtime config (`person_models/detector/`).

The reference run trains across **two RTX 4070 workers as one NCCL DDP job**
(2×12 GB, ~13.3 img/s at 1280 px, batch 2/rank), with the dataset host serving files
over sshfs and a live web dashboard tracking every pipeline stage.

---

## Pipeline at a glance

```mermaid
flowchart LR
    A[Roboflow datasets<br/>insan · sard · visdrone] --> B[Merge + class unify<br/>+ SAHI zoom patches]
    B --> C[Teacher: YOLO11x @1280<br/>2× RTX 4070 DDP]
    C --> D[Teacher eval<br/>val / test / per-source]
    D --> E[Pseudo-labelling<br/>rank 0 builds distill set]
    E --> F[Student: YOLO11n-P2 @576×1024<br/>online KD + overfit guard]
    F --> G[Rect fine-tune 16:9<br/>kept only if mAP improves]
    G --> H[Student eval]
    H --> I[Export ONNX + NCNN<br/>for Raspberry Pi 5]
```

All stages run from a single entry point (`advance_training.py`); checkpoints resume
automatically from `runs_person/yolo11x_person_teacher_v2/weights/last.pt`.

## Repository layout

```
advance_training.py     # Full pipeline: merge → teacher → distill → student → export
cluster_launch.py       # 2-node DDP launcher (no_sync patch, PG reuse, dashboard)
worker_launch.py        # Rank-1 entrypoint (reuses rank-0 dataset, disk streaming)
training_dashboard.py   # Live dashboard: progress, pipeline stages, cluster GPUs, charts
gpu_agent.py            # Tiny HTTP GPU-stats agent for remote nodes (:8767)
cloudflare_proxy.py     # Optional password proxy for publishing the dashboard
configs/
  yolo11n_p2_person.yaml  # Reference custom P2+P5 student architecture (regenerated at runtime)
scripts/
  launch_rank.sh          # Parametrized rank launcher (RANK=0/1)
  mount_master.sh         # sshfs-mount the shared project dir at the same absolute path
  start_dashboard.sh      # Dashboard launcher with cluster env
  run_cloudflare_dashboard.sh / cf_tunnel_watchdog.sh
  systemd/                # Optional units: persistent route/mount/GPU-lock on worker2
requirements.txt          # Pinned from the reference training environment
.env.example              # Every environment variable, documented
```

## Reference results (teacher, best checkpoint)

Measured on the held-out splits of the merged dataset (Dec 2026 reference run).
These are the weights used for pseudo-labelling and distillation.

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation (merged) | 0.746 | 0.576 | 0.638 | 0.327 |
| Test (merged) | 0.733 | 0.545 | 0.614 | 0.290 |
| Test · insan (ground) | 0.832 | 0.751 | 0.842 | 0.496 |
| Test · sard (ground) | 0.736 | 0.701 | 0.755 | 0.406 |
| Test · visdrone (aerial) | 0.713 | 0.504 | 0.575 | 0.254 |

Notes: recall is the weak axis (tiny/distant aerial persons); precision runs ahead of
recall, so the deployment confidence threshold trades the two. The teacher run is
truncated at its peak checkpoint — longer training overfits (recall collapses),
which the student stage's overfit guard is designed to catch earlier.

## Prerequisites

| Component | Reference setup |
|---|---|
| OS | Ubuntu 24.04+ (tested on 26.04) |
| Python | 3.14 (3.10+ should work; pin in `requirements.txt` is 3.14.4) |
| GPU | 2× NVIDIA RTX 4070 12 GB for the DDP config below; any ≥8 GB NVIDIA GPU works single-node |
| Driver / CUDA | NVIDIA driver 595.x, CUDA 13.0 (`torch 2.14.0+cu130`) |
| Network | All nodes on one LAN; a dedicated point-to-point/GbE interconnect between workers is what the reference run uses for NCCL |
| Tools | `git`, `sshfs`, `sshpass` (optional, lab convenience), `nvidia-smi` |

Datasets and pretrained weights are **not** in this repo (see below).

---

## Setup

### One-command setup (`setup.sh`)

Every node type can be provisioned with the included installer — preflight
checks, venv, pinned dependencies, pretrained weights, project directories,
`.env` template, and role services (dashboard/guardian/validator units on the
host; GPU agent + launch helpers on workers):

```bash
./setup.sh --role host     # dataset host: dashboard + guardian + validator units
./setup.sh --role worker   # GPU worker: agent + launch helpers (+ sshfs mount if MASTER_HOST set)
./setup.sh --role all --dry-run   # preview every step, change nothing
./setup.sh --role worker --with-systemd   # also install boot-persistence units (edit IPs first)
```

It is idempotent (existing venv/`.env` are preserved) and prints the exact
launch commands for your role when done. The manual steps below remain the
reference for what it does.

### 1. Clone and create the environment (every node)

```bash
git clone https://github.com/<your-username>/nidar-person-training.git
cd nidar-person-training

python3.14 -m venv ~/NIDAR
source ~/NIDAR/bin/activate
pip install -r requirements.txt
```

> `torch==2.14.0+cu130` in `requirements.txt` pulls from PyPI's CUDA 13 wheels; if your
> driver is older, install the matching `torch` build first per
> [pytorch.org](https://pytorch.org/get-started/locally/), then the rest.

### 2. Get pretrained weights (once, on the dataset host)

```bash
python3 - <<'PY'
from ultralytics import YOLO
YOLO("yolo11x.pt")   # teacher init (auto-downloads)
YOLO("yolo11n.pt")   # student init (auto-downloads)
PY
```

### 3. Configure environment

```bash
cp .env.example .env   # then edit; export the values (the scripts read them directly)
export ROBOFLOW_API_KEY=...        # roboflow.com → Settings → API key
```

Datasets (`insan`, `sard`, `visdrone`) auto-download from Roboflow into
`datasets/raw/` on first run (requires `ROBOFLOW_API_KEY`). Local folder datasets can
be added via `EXTRA_DATASETS` in `advance_training.py` (must contain `data.yaml`).

### 4. Single-node fallback (works today, no DDP)

`scripts/solo_train.py` runs the full student stage on **one** GPU (the DDP
epoch-end desync in ERR-10 cannot occur single-rank): batch 16, KD on,
validation on, dataloader workers 0 (in-process loading — see ERR-10/ERR-16),
reusing your local distill copy if present. Slower than a healthy DDP pair,
but it produces checkpoints today:

```bash
DATASET_CACHE=off python3 scripts/solo_train.py --yes --trust-teacher
```

### 5. Single-node smoke test (optional but recommended)

```bash
python3 advance_training.py --yes --profile optimal_edge
# smaller profile = faster sanity check; Ctrl-C after epoch 1 if it starts
```

### 5. Two-node DDP cluster

Topology used by the reference run: a **dataset host** (also serves the dashboard)
mounts the project over sshfs to both GPU workers **at the same absolute path**, so
both ranks open identical files. Rank 1 never rebuilds the merged dataset — it waits
for rank 0's yamls (mtime-stable) and reuses them, and streams images from disk
(`DATASET_CACHE=off`) instead of RAM-caching ~54 GB over the network.

On the dataset host, expose the project directory, e.g. bind-mount or symlink:

```bash
# dataset host: make the project available at a stable path, e.g. ~/nidar_training
```

On each worker:

```bash
# route to the dataset host via the interconnect gateway (if on a separate subnet):
sudo ip route add <MASTER_IP>/32 via <GATEWAY_IP> dev <IFACE>

# mount the project at the same absolute path:
MASTER_HOST=<MASTER_IP> MASTER_USER=<user> LOCAL_MNT="$HOME/nidar-person-training" \
  ./scripts/mount_master.sh
```

**Launch rank 0** (worker1; opens the TCPStore rendezvous on `MASTER_PORT`):

```bash
RANK=0 MASTER_ADDR=<worker1-interconnect-ip> NCCL_SOCKET_IFNAME=<iface> \
TEACHER_BATCH_OVERRIDE=4 TEACHER_IMGSZ_OVERRIDE=1280 DATASET_CACHE=off \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
~/NIDAR/bin/python -u worker_launch.py --yes 2>&1 | tee -a ~/single_train.log
```

**Launch rank 1** (worker2; same command, `RANK=1`, add `--trust-teacher` to reuse an
existing teacher checkpoint instead of retraining):

```bash
RANK=1 MASTER_ADDR=<worker1-interconnect-ip> NCCL_SOCKET_IFNAME=<iface> \
TEACHER_BATCH_OVERRIDE=4 TEACHER_IMGSZ_OVERRIDE=1280 DATASET_CACHE=off \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
~/NIDAR/bin/python -u worker_launch.py --yes --trust-teacher 2>&1 | tee -a ~/worker2_train.log
```

`scripts/launch_rank.sh` wraps exactly this (env-driven, no hardcoded IPs/passwords).

Key settings for the reference run: teacher global batch 4 = **2 images/rank @1280 px**
(batch 4/rank OOMs on dense batches), `nbs=64` gradient accumulation, and the
cluster's `no_sync` patch (gradients all-reduce only on optimizer-step micro-batches)
so the GbE interconnect is not saturated every step.

**Local distill copies (important for speed):** after the first pseudo-labelling,
rsync `datasets/distill/` (~6 GB) to `~/nidar_local/distill/` on **each worker**.
`worker_launch.py` then trains that rank from its local NVMe copy (auto-resyncing if
the shared set is rebuilt) — reading JPEGs over sshfs (~35 MB/s + latency spikes)
starves the dataloaders and stalls both ranks at sync points. Relaunches also reuse
an existing distill build when its label count matches the merged train set and it is
newer than the teacher checkpoint (delete `datasets/distill/` to force a rebuild).

### 6. Dashboard and GPU agents

```bash
# dataset host (rank 0 side): live dashboard on :8766
CLUSTER_NODES="<master-ip>:master,<worker1-ip>:worker1,<worker2-ip>:worker2" \
CLUSTER_SSH_USER=<user> CLUSTER_SSH_PASSWORD='...' \
./scripts/start_dashboard.sh 8766
# → http://127.0.0.1:8766/   (progress, 8-stage pipeline tracker, distill labelling
#    counts, charts, cluster GPU table, terminal tail)
```

Each worker optionally runs the HTTP GPU agent (preferred by the dashboard over SSH):

```bash
setsid -f ~/NIDAR/bin/python gpu_agent.py --host 0.0.0.0 --port 8767
```

To publish the dashboard publicly (optional), `scripts/run_cloudflare_dashboard.sh`
puts a password proxy + Cloudflare Quick Tunnel in front of it (random URL per start;
see comments in the script). **Never expose the dashboard without the proxy.**

### 7. Persistence across reboots (optional, worker on a routed subnet)

`scripts/systemd/` contains units that restore, at boot: the host route to the
dataset host, GPU persistence + clock lock (`nvidia-smi -lgc`), CPU `performance`
governor, and the sshfs mount (auto-restarting). Edit the helper paths/IPs in the
units, install with `sudo systemctl enable`, done.

---


## Local-AI guardian (24×7 autonomous monitor)

`guardian/local_ai_guardian.py` runs on the dataset host under a systemd user
service and watches the training around the clock: dashboard progress, log/batch
freshness, per-worker GPU/RAM/swap/process/mount health (SSH probes), and kernel
OOM counters. Rule-based detection escalates anomalies to a **local Ollama model**
(default `qwen2.5:3b`, fully offline; a larger coder model can be configured) which
diagnoses the issue and may trigger only allowlisted fixes — restart a dead rank,
remount sshfs, restart GPU agents/dashboard — under cooldown + hourly circuit
breakers, with a deterministic rule fallback when the model is unreachable.
Every verdict and action is audit-logged (`guardian/guardian.log`, `alerts.log`).
It notably does **not** fire GPU-idle/batch-stall interventions during merge/eval
phases or in the post-restart grace window, where 0% GPU is normal.

While per-epoch validation is disabled during training (ERR-10 workaround), the
master node also runs `guardian/master_validator.py`: it snapshots each epoch
checkpoint, evaluates it on the host GPU (P/R/mAP50/mAP50-95), tracks the best
epoch, and applies the overfit guard — all surfaced in the dashboard's
"Master Validation & Overfit Guard" panel.

## Jetson Nano (Maxwell, 4 GB) deployment

A Nano-optimized variant lives in [`jetson_nano/`](jetson_nano/): on-device
training config (batch 2 · 640² · AMP FP16 · KD via prebuilt distill labels),
TensorRT FP16 export path, and a benchmark harness. See
[`jetson_nano/README.md`](jetson_nano/README.md). The teacher never runs on
Nano — the student is the deployment model there, as designed.

## Documentation

- **[Setup & pipeline handbook](docs/PIPELINE_AND_SETUP.md)** — deep-dive: architecture, stage-by-stage flow, distributed-training mechanics, fresh-machine setup, operations.
- **[Error & incident log](docs/ERROR_LOG.md)** — every failure, root cause, and fix.

## Error & incident log

- **[Debugging explained](docs/DEBUG_EXPLAINED.docx)** — the full story as a readable document: every bug, how it was hunted, and what the evidence proved.
[`docs/ERROR_LOG.md`](docs/ERROR_LOG.md) documents every failure hit while bringing
this pipeline up — symptoms, evidence, root causes, fixes, and the one still-open
epoch-end collective desync — including the diagnostic playbook used to crack them.

## Configuration reference

| Variable | Meaning | Reference value |
|---|---|---|
| `RANK` / `WORLD_SIZE` / `LOCAL_RANK` | DDP identity per worker | `0/2/0`, `1/2/0` |
| `MASTER_ADDR` / `MASTER_PORT` | TCPStore rendezvous (rank 0) | worker1 interconnect IP / `29500` |
| `NCCL_SOCKET_IFNAME` | Interconnect NIC for NCCL | e.g. `enp0s31f6` |
| `TEACHER_BATCH_OVERRIDE` | Teacher global batch | `4` (=2/rank) |
| `TEACHER_IMGSZ_OVERRIDE` | Teacher train size | `1280` |
| `DATASET_CACHE` | `ram` / `disk` / `off` (stream) | `off` on workers |
| `STUDENT_BATCH_OVERRIDE` | Student global batch (DDP splits per rank) | `32` (=16/rank) |
| `KD_TEACHER_CHUNK_OVERRIDE` | Teacher micro-batch for online KD | `8` |
| `NCCL_TIMEOUT_S` | Process-group watchdog timeout (s) | `3600` diag / `10800` default |
| `CLUSTER_DISABLE_NO_SYNC_PATCH` | Set `1` to skip the DDP no_sync patch | `0` (patch on) |
| `DEPLOY_PROFILE` | Student deployment resolution | `max_range` (576×1024) |
| `ROBOFLOW_API_KEY` | Roboflow dataset download | from roboflow.com |
| `CLUSTER_NODES` | Dashboard cluster panel | `ip:role,ip:role,...` |
| `TRAINING_LOG_FILE` | Log the dashboard tails | `output/training.log` |

Deployment profiles (`DEPLOY_IMGSZ`): `ultra_fast` 288×512 · `optimal_edge` 320×576 ·
`balanced` 384×672 · `high_accuracy` 480×832 · `max_range` 576×1024.
Teacher: 150 epochs, AdamW lr 5e-4, patience 30. Student: 200 epochs, SGD lr 0.01,
patience 50, online KD (teacher @1280, chunk 2, every 2nd batch), overfit guard after
epoch 30, then a 20-epoch rect fine-tune kept only if val mAP improves.

## Troubleshooting (hard-won)

- **`nvidia-smi` NVML mismatch after a driver upgrade** — userspace libs updated but the
  kernel module is still old (`/var/run/reboot-required`). Reboot the node; training
  (torch CUDA) may appear fine while `model.to('cuda')` asserts in NVML.
- **Rank 1 `Connection refused` on the rendezvous** — rank 0 isn't listening yet, or a
  stale store from a killed attempt is alive. Kill both ranks cleanly, confirm nothing
  listens on `MASTER_PORT`, relaunch rank 0 first.
- **Validation RAM OOM** — Ultralytics doubles dataloader workers for validation; on
  14 GB nodes cap this (the reference venvs patch `workers * 2 → workers` in
  `models/yolo/detect/train.py`, marker `_cluster_val_workers_patch`).
- **Second `train()` in one process** — PyTorch forbids re-initializing the default
  process group; `cluster_launch.py` reuses the existing group for student/rect stages.
- **Standalone `model.val()` before any `train()`** — the validator still calls
  `dist.get_*`; `safe_val()` initializes the group from launcher env first.
- **KD hooks under DDP** — callbacks receive the DDP wrapper; `_unwrap_ddp()` in
  `advance_training.py` must be used before touching `.model` / `init_criterion()`.
- **RAM OOM at first validation spawn (14 GB nodes)** — train workers stay resident
  while val workers spawn; batch 16 + 8+8 workers + `.npy` disk cache OOM-killed a
  rank at epoch-1 validation (forkserver `pickle data was truncated` on the peer).
  Reference configuration: 6 workers/rank, `DATASET_CACHE=off` with local NVMe copies,
  plus a 16 GB swapfile (`vm.swappiness=10`) as a safety net.

## Data & licensing

Datasets are downloaded from Roboflow (`insan`, `sard`, `visdrone` projects) under their
respective licenses and are **not redistributed** here. Only person-like classes are
kept and unified to class 0 (`person`). Ultralytics YOLO is AGPL-3.0 — see `LICENSE`
note. Exported student artifacts land in `person_models/detector/` (gitignored).

## Security notes

- No credentials are committed: API keys/passwords come from the environment
  (`.env.example` documents every variable). **Rotate any key that was ever pasted
  into a tracked file.**
- Prefer SSH key auth over `sshpass` outside a trusted lab LAN.
- Publish the dashboard only behind `cloudflare_proxy.py` (or your own auth proxy).
