# NIDAR Training System — Setup & Pipeline Handbook

*What this system does, how every piece fits together, and how to set it up from
scratch. For incident history and root-cause analyses, see
[`ERROR_LOG.md`](ERROR_LOG.md).*

---

## 1. The goal in one paragraph

A drone flies at 5–45 m altitude. From that height a person may occupy only
**7–70 pixels** in the camera frame. We need a detector that finds those people
in real time on a **Raspberry Pi 5** — a tiny computer with a fraction of a
datacenter GPU's power. The strategy used here is **teacher–student distillation**:

1. Train a large, accurate **teacher** model (YOLO11x, 57M parameters) on a
   powerful multi-GPU cluster.
2. Use the teacher to pseudo-label a large training set.
3. Train a tiny **student** model (custom YOLO11n-P2, ~3M parameters) that is
   both accurate *and* fast enough for the Pi 5, guided by the teacher's
   knowledge (not just ground-truth boxes).
4. Export the student to ONNX + NCNN for deployment, with a generated runtime
   config so the deployment code can never drift from the training config.

Everything — dataset merging, teacher training, pseudo-labelling, student
training, evaluation, export, the live dashboard, and an autonomous monitoring
agent — is orchestrated by one script, `advance_training.py`, launched as a
**3-node distributed job** across three RTX 4070 workstations (master + 2 workers).

## 2. Hardware topology and component roles

```
                        ┌─────────────────────────────────────────┐
                        │  MASTER / DATASET HOST  (laptop)        │
                        │  • owns the project files + datasets    │
                        │  • serves them over sshfs (same paths)  │
                        │  • dashboard GUI :8766                  │
                        │  • validation + overfit guard (master)  │
                        │  • local-AI guardian daemon (24×7)      │
                        │  GPU: RTX 5050 (idle during training)   │
                        └───────┬───────────────────┬─────────────┘
                     sshfs + GUI│                   │ sshfs via
                                │                   │ worker1 gateway
                 ┌──────────────▼───────┐  ┌────────▼──────────────┐
                 │ WORKER1 (rank 0)     │  │ WORKER2 (rank 1)      │
                 │ RTX 4070 12 GB       │◄─┤ RTX 4070 12 GB        │
                 │ TCPStore rendezvous  │NCCL│ local NVMe dataset  │
                 │ local NVMe copy      │TCP │ copy + sshfs mount  │
                 └──────────────────────┘  └───────────────────────┘
                    interconnect NIC (1 GbE, dedicated subnet)
```

| Node | Role | Why it's shaped this way |
|---|---|---|
| **Master (rank 0)** | Dataset host over sshfs; rank 0; dashboard; optional master-side validation/guardian | Training files live in exactly one place — no sync drift between nodes. Hosts the TCPStore rendezvous. |
| **Worker1 (rank 1)** | DDP rank 1 | Trains on its shard of each batch; reads code/data via sshfs and local distill copy. |
| **Worker2 (rank 2)** | DDP rank 2 | Same role as worker1 on the second subnet. |

**Same-path rule:** both workers mount the master's project directory at the
*identical absolute path* (e.g. `/home/<user>/nidar-person-training`) via sshfs.
The pipeline code uses absolute paths derived from `__file__`, so identical
mounts mean identical paths on every node — relaunching on either worker "just
works", and there is exactly one copy of datasets/checkpoints to reason about.

**Local-copy rule (speed):** each worker keeps an NVMe copy of the distill
dataset (`~/nidar_local/distill`) and trains from it via a per-rank local YAML.
Reading JPEGs over sshfs (~35 MB/s + latency spikes) starved dataloaders and
stalled both ranks; local reads removed that stall class entirely.

## 3. Software stack

| Component | Version (reference run) | Role in one line |
|---|---|---|
| Ubuntu | 26.04 (24.04+ works) | Worker OS |
| Python | 3.14.4 | All training code |
| PyTorch | 2.14.0+cu130 | Autograd, DDP, AMP |
| Ultralytics | 8.4.183 | YOLO training/validation/export engine |
| NCCL | 2.30.7 | GPU↔GPU gradient transport over TCP sockets |
| NVIDIA driver | 595.x | CUDA 13.0 runtime |
| Roboflow Python | 1.7.5 | Dataset download from Roboflow projects |
| sshfs / sshpass | system | Shared filesystem; lab-convenience auth |

Full pins: [`requirements.txt`](../requirements.txt) (exported from the training
venvs with `pip freeze`).

## 4. End-to-end pipeline flow

```
Roboflow datasets ──► [1 Merge] ──► [2 Teacher train] ──► [3 Teacher eval]
                                                              │
                              ┌───────────────────────────────┘
                              ▼
                        [4 Pseudo-label] ──► distill dataset
                              │
                              ▼
                        [5 Student train + online KD] ──► [6 Rect fine-tune]
                              │                                   │
                              └──────────────┬────────────────────┘
                                             ▼
                                    [7 Eval + Export ONNX/NCNN]
                                             │
                                             ▼
                                     person_models/detector/<run>/  →  Pi 5
```

All stages run sequentially inside one process (`run_detector_pipeline`).
A separate ReID stage (`run_reid_pipeline`, OSNet triplet model) can follow in
the same script; it is independent of detection and disabled by default flags
in most runs.

### Stage 1 — Dataset merge and preparation

- **Inputs:** Roboflow projects `insan`, `sard`, `visdrone` (auto-downloaded to
  `datasets/raw/<tag>/` on first run; needs `ROBOFLOW_API_KEY`), plus optional
  local folders listed in `EXTRA_DATASETS`.
- **Class unification:** every source class whose lower-cased name is in
  `KEEP_NAMES` (`person`, `pedestrian`, `people`, `human`, `insan`) is remapped
  to class `0 = person`. Known non-persons (vehicles, animals…) are dropped
  silently; anything unknown triggers a confirmation prompt (bypass: `--yes`).
  Reference run: 344,082 non-person label lines dropped.
- **SAHI-style zoom patches:** images are also tiled into zoomed crops
  (`SLICE_ZOOM=2.0`, minimum source 480 px) so tiny persons become large enough
  to learn from — 7,378 patches in the reference run.
- **Outputs:** `datasets/merged/` (train/valid/test images+labels, symlinked
  where possible) and `data_merged.yaml` (written **last** — rank 1 uses
  YAML existence + mtime-stability as the "merge finished" signal).
- **Who runs it:** rank 0 only. Rank 1's launcher (`worker_launch.py`) stubs
  this stage out entirely and waits for rank 0's YAMLs.

### Stage 2 — Teacher training (YOLO11x @ 1280 px)

- **Model:** `yolo11x.pt` (COCO-pretrained), single class, 1280×1280 input —
  large enough that a 10 px person in the source becomes learnable.
- **Config (reference):** 150 epochs max, AdamW lr 5e-4 cosine, global batch
  **4 (= 2/rank)** with `nbs=64` gradient accumulation, patience 30,
  `close_mosaic=15`. Batch 4/rank @1280 **OOMs** VRAM on dense batches — the
  "2/rank" figure is a measured limit, not a preference.
- **Resume:** if `runs_person/yolo11x_person_teacher_v2/weights/last.pt`
  exists, training resumes from it (optimizer/scheduler/EMA restored by
  Ultralytics) instead of discarding finished epochs.
- **Dataset signature:** on completion the run records
  `dataset_signature.json`. If the dataset/class definition later changes, the
  signature mismatches and the pipeline refuses to reuse the teacher (or
  `--trust-teacher` overrides — used to truncate the reference teacher at its
  peak checkpoint, epoch 38, after metrics declined; see ERROR_LOG ERR-10
  context and the results table in the README).

### Stage 3 — Teacher evaluation

Full val + test + per-source test breakdowns (P/R/mAP per source dataset) via
`evaluate_all()` at 1280 px, plus a recall-by-person-size/crowd analysis
(`compute_recall_breakdown`). This is the honest quality gate for the teacher
before it is trusted to label data: on visdrone (aerial) recall is ~0.50 — the
teacher misses half of tiny persons, which is exactly why pseudo-labels are
*merged with* ground truth rather than replacing it (next stage).

### Stage 4 — Pseudo-labelling (the "distill" dataset)

- The teacher runs inference (TTA on, conf ≥ 0.60, tiny persons ≥ 0.45) over
  every merged-train image.
- **Two-zone fusion per image:** ground-truth boxes are always kept; a teacher
  box is added only if it doesn't duplicate a GT box (IoU ≥ 0.20 → rejected as
  duplicate) and passes aspect/shape validity. Reference run:
  174,339 GT boxes + 3,770 teacher boxes added (77,842 duplicates, 3,147
  low-confidence rejected).
- **Distributed safety:** only rank 0 writes this directory (rank 1 waits on a
  token marker) — both ranks racing an `rmtree` here was a real bug (ERR-05).
- **Reuse:** relaunches skip the ~28 min rebuild when the existing build's
  label count matches the merged train count and its marker is newer than the
  teacher checkpoint. Delete `datasets/distill/` to force a rebuild.

### Stage 5 — Student training (custom YOLO11n-P2 + online distillation)

This is the stage that produces the deployable model. Three ideas combine:

1. **A stride-4 (P2) detection head.** Stock YOLO11n detects at strides
   8/16/32 — a person 12 px tall is ~1.5 cells on the finest stride, nearly
   invisible. The custom student (`configs/yolo11n_p2_person.yaml`, regenerated
   at runtime) adds a stride-4 head (and keeps stride-32 for large near
   persons), at the cost of more compute — worth it on a Pi 5 for small-person
   recall.
2. **Deployment-sized rectangular input.** Default profile `max_range` =
   576×1024 (16:9, matching the drone camera). Other profiles trade range for
   FPS (see §7). Rectangular batches are grouped by aspect ratio.
3. **Online knowledge distillation (KD).** The frozen teacher runs *alongside*
   the student during training (input upsampled to the teacher's 1280 px so
   persons appear at their trained scale). Three losses are added to the normal
   detection loss:
   - **CWD (channel-wise distillation):** foreground-weighted KL alignment of
     student/teacher feature channels per scale, via small 1×1 projector
     modules registered into the optimizer.
   - **Logit distillation:** binary-cross-entropy between student and teacher
     classification maps, weighted toward foreground the teacher is confident
     about.
   - **DFL distillation:** KL between student/teacher bounding-box distribution
     bins, rescaled across strides.
   Feature scales are paired by **effective stride** (teacher stride ÷
   upsample factor vs student stride), greedy by log-ratio, max ratio 1.6.
   KD runs every 2nd batch (teacher forward is the expensive part), in
   micro-chunks of 2–8 with automatic halving on OOM.

- **Config (reference):** 200 epochs, SGD lr 0.01 cosine, global batch **16
  (split across 3 ranks, ~5/rank in the current config)**, `nbs=64`, patience 50, mosaic until the final 20 epochs.
  An **overfit guard** watches train-vs-val loss slopes (window 4, armed from
  epoch 30) and stops training early if train falls while val rises past the
  best-mAP epoch. Master-side `guardian/master_validator.py` can also evaluate
  saved checkpoints on the master's idle GPU.
- **Data:** the distill set from Stage 4, read from each worker's **local NVMe
  copy** (see the local-copy rule in §2). In-training validation is enabled
  (`CLUSTER_ALL_RANK_VAL=1`) with epoch barriers (`CLUSTER_EPOCH_BARRIER=1`);
  rank-0 standalone validation/export uses a single-rank forced path and
  broadcast handshakes (ERR-10/17 resolved, 21 Dec 2026).

### Stage 6 — Rectangular fine-tune (optional, kept only if better)

20 epochs at the exact deployment resolution with `rect=True`, no mosaic/mixup,
low LR. The result is adopted **only if** its val mAP50-95 beats the
pre-fine-tune checkpoint (compared via `quick_val_map` on both) — otherwise the
earlier checkpoint is kept. Skipped automatically if the overfit guard fired.

### Stage 7 — Evaluation and export

- Full val/test/per-source evaluation of the final student at deployment size.
- Export via Ultralytics to **ONNX** and **NCNN** (Pi 5 runtime), copied to
  `person_models/detector/<run>/onnx/` and `.../ncnn/` (plus `<run>/pt/student_best.pt`)
  with a generated `pi_runtime_config.py` (letterbox geometry, strides, candidate
  count) so the robot-side code imports exact training-time constants instead of
  duplicating magic numbers. `<run>` defaults to `run2` (`DETECTOR_RUN` env).

## 5. How the 3-node distributed training actually works

**Ranks and the rendezvous.** Each node runs one process = one DDP *rank*.
Rank 0 (master) starts a TCPStore on `MASTER_ADDR:MASTER_PORT`; ranks 1/2 connect to it.
All three then call `init_process_group(backend="nccl", rank=…, world_size=3)`.
Every `train()` call after the first reuses that process group (PyTorch forbids
re-initializing it; `cluster_launch.py` patches Ultralytics to make repeat
inits no-ops — ERR-06).

**What gets synchronized, and when.** Each rank sees half of every batch
(DistributedSampler shards). Gradients must be averaged across ranks before each
optimizer step. Two optimizations matter on a 1 GbE interconnect:

- **Gradient accumulation:** with global batch 32 and `nbs=64`, each optimizer
  step consumes 2 micro-batches per rank. The default DDP would all-reduce
  gradients on *every* micro-batch and throw most of it away — the cluster's
  **no_sync patch** toggles `require_backward_grad_sync` off except on the
  optimizer-step micro-batch, cutting synchronization traffic ~accumulate×.
  (Teacher training at batch 4/rank accumulates 16× — there the patch is the
  difference between usable and link-saturated.)
- **NoSync correctness:** averaging accumulated gradients once at the step is
  mathematically identical to averaging-then-summing every micro-batch (up to
  floating-point association), because accumulation is linear.

**The epoch-end transition (ERR-10, resolved 2026-12-21).** Earlier epoch-tail
failures were traced to KD aligner OOM and to `final_eval()` stripping shared
`best.pt`/`last.pt` on rank 0 while followers read it over sshfs. The cluster
now uses a DDP-safe `final_eval` (atomic temp+replace, then
`broadcast_object_list` status), file-based rank sync reports, optional epoch
barriers, and Ultralytics file-hash parity checks in preflight. All-rank
validation (`CLUSTER_ALL_RANK_VAL=1`) is enabled and was verified by the 3-rank
smoke (identical sync reports, validation finished on all ranks, `ALL_OK`).

**Rank-0-only standalone validation/export.** Standalone `safe_val()` and
`export_detector()` run the heavy work on rank 0, force Ultralytics globals to
single-rank mode, and broadcast compact metrics/errors so followers do not race
or deadlock on shared files.

## 6. Companion services

| Service | Where | What it does |
|---|---|---|
| **Dashboard** (`training_dashboard.py`, :8766) | Master | Live progress (overall/epoch/val bars), the **8-stage pipeline tracker**, pseudo-labelling counts, master-validation panel (per-epoch P/R/mAP table + chart + best epoch + guard verdict), cluster GPU table, charts from `results.csv`, terminal tail. APIs: `/api/data`, `/api/status`. |
| **GPU agent** (`gpu_agent.py`, :8767) | Each worker | Tiny HTTP server exposing `nvidia-smi` stats (with a torch fallback when NVML is broken). The dashboard queries it before falling back to SSH. |
| **Local-AI guardian** (`guardian/local_ai_guardian.py`) | Master, systemd user service, 24×7 | Every 60 s: dashboard + log freshness + per-worker SSH probes (GPU, RAM/swap, process counts, mount health, OOM counters). Rule-based detection (dead rank, batch stall, stale log, GPU idle, RAM critical, new OOM, dead mount) escalates anomalies to a **local Ollama model** for diagnosis; only allowlisted fixes may execute (restart dead ranks in order, remount sshfs, restart agents/dashboard), under a global 15-min mutation cooldown, hourly restart cap, and a 20-min post-restart grace. Deterministic fallback rules cover the unambiguous cases if the model is unreachable. Full audit in `guardian/guardian.log`. |
| **Master validator** (`guardian/master_validator.py`) | Master, on idle GPU | Snapshot-per-epoch capture + full-metric val evaluation + overfit guard + best-epoch tracking (see §5). |
| **Cloudflare publisher** (optional) | Master | Password proxy + Quick Tunnel to share the dashboard publicly. Never expose the dashboard without it. |

Guardian safety properties worth knowing: the model can never run arbitrary
shell (strict JSON verdict → allowlisted action enum), `kill_leftovers` is
executor-internal only (it killed a healthy run once when model-selectable —
ERR-13), and idle/stall interventions are suppressed outside true training
stages and during the post-restart grace (merge/eval legitimately sits at 0% GPU).

## 7. Configuration reference

**Deployment profiles** (`DEPLOY_PROFILE`, student input size):

| Profile | Input (H×W) | Character |
|---|---|---|
| `ultra_fast` | 288×512 | Max Pi 5 FPS, shortest range |
| `optimal_edge` | 320×576 | Sweet spot for Pi 5 |
| `balanced` | 384×672 | Medium altitude |
| `high_accuracy` | 480×832 | Maximum small-person range |
| `max_range` (default) | 576×1024 | Longest range, slowest |

**Key training constants** (in `advance_training.py`): teacher epochs 150 /
patience 30 / lr 5e-4 AdamW; student epochs 200 / patience 50 / lr 0.01 SGD;
KD: teacher input 1280, chunk 4–8, every 2 batches, CWD λ1.5, logit λ1.0,
DFL λ1.5, τ=2.0.

**Environment variables** — see [`.env.example`](../.env.example) for the full
annotated list (DDP rendezvous, batch/KD overrides, cache mode, dashboard
cluster nodes, `ROBOFLOW_API_KEY`, …). Launchers read them; nothing secret is
committed.

## 8. Setup from scratch

### Hardware & OS
- 3× NVIDIA workstations (reference: RTX 4070 12 GB, 14 GB RAM, Ubuntu) on a
  common LAN (master bridges two subnets in the current setup); 1 node also
  serves the project over sshfs and hosts the dashboard.
- Enable passwordless sudo for your user on all nodes (the guardian and
  installers use it), and SSH key auth between all pairs (password auth via
  `sshpass` is supported for lab convenience).

### Per-node software
```bash
git clone https://github.com/<user>/nidar-person-training.git
cd nidar-person-training
python3.14 -m venv ~/NIDAR
source ~/NIDAR/bin/activate
pip install -r requirements.txt
python3 -c "from ultralytics import YOLO; YOLO('yolo11x.pt'); YOLO('yolo11n.pt')"
```
Set `ROBOFLOW_API_KEY` (roboflow.com → Settings → API key) in your environment.

### Shared filesystem (the same-path trick)
On the host, expose the project at a stable path (here: `~/nidar_training`).
On each worker, mount it **over the same absolute path** the host uses:
```bash
MASTER_HOST=<host-ip> MASTER_USER=<user> LOCAL_MNT="$HOME/nidar-person-training" \
  ./scripts/mount_master.sh
```
If workers sit on a routed subnet behind worker1, add a host route first
(`10.42.0.1/32 via <gateway> dev <iface>` — see `scripts/systemd/` to persist).

### First distill build → local copies
The first pipeline run builds `datasets/distill/` on the host (~28 min
pseudo-labelling). Afterwards, copy it locally on each worker:
```bash
rsync -a <host>:<project>/datasets/distill/ ~/nidar_local/distill/
```
`worker_launch.py` then trains each rank from its local copy automatically
(re-syncing if the shared build is ever rebuilt — counts are compared).

### Launch (order matters)
```bash
# worker1 (rank 0) — opens the rendezvous:
RANK=0 MASTER_ADDR=<worker1-interconnect-ip> NCCL_SOCKET_IFNAME=<iface> \
  ~/NIDAR/bin/python -u worker_launch.py --yes --trust-teacher   # if reusing a teacher

# worker2 (rank 1) — a few seconds later:
RANK=1 MASTER_ADDR=<worker1-interconnect-ip> NCCL_SOCKET_IFNAME=<iface> \
  ~/NIDAR/bin/python -u worker_launch.py --yes --trust-teacher

# master host — dashboard + guardian + validator:
./scripts/start_dashboard.sh 8766
systemctl --user enable --now nidar-guardian.service
python3 guardian/master_validator.py &
```
`scripts/launch_rank.sh` wraps the rank launches with the reference defaults
(batch 32, KD chunk 8, timeout 3600 s, teacher 1280 px batch 4, disk-streaming
cache). Add `--trust-teacher` only when deliberately reusing a checkpoint
without its dataset signature.

### Persistence across reboots (workers)
Install `scripts/systemd/nidar-cluster.service` (host route, GPU persistence +
clock lock, CPU performance governor) and `nidar-mount.service` (sshfs mount,
auto-restart) — edit the helper variables for your IPs/interfaces first.
Also recommended on 14 GB nodes: a 16 GB swapfile with `vm.swappiness=10`
(so memory spikes degrade to slowness instead of OOM-kills; see ERR-12).

### Pre-flight checklist
- [ ] `nvidia-smi` works and driver versions match userspace (reboot after any
      driver upgrade — ERR-04)
- [ ] `ping` + SSH succeed host↔workers and worker1↔worker2
- [ ] sshfs mount lists `datasets/merged` on both workers; local distill copies
      report 22,770 labels on both
- [ ] `ss -ltn | grep 29500` free on worker1 before launching rank 0
- [ ] Dashboard shows all three nodes `ok=True` in the cluster panel

## 9. Day-to-day operations

- **Watch:** dashboard `:8766` (progress + pipeline stage + labelling counts +
  master-validation panel + cluster table), or `tail -f output/training.log`.
- **Resume:** relaunches are safe — teacher resumes from `last.pt`, distill is
  reused, student restarts its epoch count (keep epoch snapshots from the
  master validator; they are never overwritten).
- **Restart a dead rank:** kill leftovers with the exact bracket patterns in
  ERR-16, then relaunch that rank's script (rank 0 first if both are down).
  Or let the guardian do it — it is designed for exactly this.
- **Where things live:** checkpoints `runs_person/*/weights/`, epoch snapshots
  `runs_person/yolo11n_person_student_max_range/snapshots/`, exports
  `person_models/detector/<run>/` (`run2` by default), logs `output/training.log` (+ per-worker
  `~/single_train.log` / `~/worker2_train.log`), guardian audit
  `guardian/guardian.log`, master-eval results `guardian/master_eval.log`.

## 10. Glossary

- **DDP** — DistributedDataParallel: one process per GPU, gradients averaged.
- **Rank** — a process's identity in the group (0 = worker1, 1 = worker2 here).
- **TCPStore** — the rendezvous key-value store ranks use to find each other.
- **NCCL** — NVIDIA Collective Communications Library; moves gradients over TCP
  sockets on this cluster (no InfiniBand).
- **Accumulate / nbs** — gradient accumulation steps; `nbs=64` means the
  optimizer steps after seeing 64 images, however many micro-batches that is.
- **EMA** — exponential moving average of weights; usually the evaluated model.
- **KD / CWD / DFL** — knowledge distillation / channel-wise distribution /
  distribution focal loss (box-distribution regression).
- **SAHI** — slicing-aided inference/hyper-inference; here, zoomed tiling used
  as training augmentation for tiny persons.
- **Distill set** — datasets whose labels = ground truth ∪ teacher additions.

*Incidents, root causes, and the diagnostic playbook: [`ERROR_LOG.md`](ERROR_LOG.md).*
