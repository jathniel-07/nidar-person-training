# NIDAR Person Detection - Architecture, Pipeline & Glossary

A deep reference for the codebase in this repository: what each file does, how a
training run flows end to end, how the 3-node cluster is wired, and what every
term/acronym means. Written to be read top-to-bottom once, then used as a lookup.

> Terminology note: **NIDAR** is the project name. This document does not expand
> it because the codebase defines it as a name, not an acronym.

---

## 1. What this project does

It trains a **small-person aerial detector** for a drone:

1. Downloads/merges three person datasets (ground-level + aerial), unifies all
   person-like classes into a single class `person`.
2. Slices training images into zoomed patches so tiny people become trainable.
3. Trains a large **teacher** (YOLO11x) and evaluates it.
4. Uses the teacher to **pseudo-label** the dataset offline and to provide
   **online knowledge distillation** targets while a small **student** trains.
5. Trains a custom **P2 student** (YOLO11n with an extra stride-4 head) so people
   only a few pixels tall are still detectable.
6. Rectangular fine-tunes, evaluates, and exports **ONNX + NCNN** plus a
   `pi_runtime_config.py` contract for the Raspberry Pi 5.

The target is a 0-45 m range at 576x1024 (the `max_range` profile), with a
Raspberry Pi 5 (Cortex-A76) running NCNN at deployment time.

---

## 2. Repository layout

| Path | Role |
|---|---|
| `advance_training.py` | The whole training pipeline: config, datasets, teacher, pseudo-labelling, KD, student training, evaluation, export. ~2.7k lines. |
| `cluster_launch.py` | DDP wrapper: sets world size, patches the installed Ultralytics trainer on disk, reuses the process group across train stages, starts the in-process dashboard. |
| `worker_launch.py` | Per-rank launcher (runs on every node, including rank 0): batch/KD overrides, dataloader patches, validation structure, per-rank sync report, faulthandler, local dataset copies. |
| `training_dashboard.py` | Zero-dependency web dashboard (HTTP server + HTML/JS) showing progress, pipeline stages, live activity, GPUs and the log tail. |
| `guardian/` | Supervisory tooling: `master_validator.py` (offline per-epoch evaluation of the student on the master GPU), `local_ai_guardian.py` (LLM-based supervisor), `make_debug_doc.py` (generates the debug/architecture document), `stall_faulthandler_capture.py` (stack dump of a stalled rank). |
| `jetson_nano/` | Edge deployment/training variants (`train_nano.py`, `bench_nano.py`) for the Jetson Nano. |
| `scripts/` | Helper scripts (`solo_train.py`, `preflight_cluster.sh` - package/driver/network parity check before a launch). |
| `docs/` | This document, `ERROR_LOG.md`, `PIPELINE_AND_SETUP.md`, `DEBUG_APPEND_LOG.md`, `CHANGES_2026-12-20_cluster_sync.md`. |
| `configs/`, `datasets/`, `runs_person/`, `person_models/` | Run configs, datasets, training runs, exported models. |

Cluster launch scripts live in the home directory:

| Script | Role |
|---|---|
| `~/nidar_launch_cluster.sh` | Launches rank 0 locally, ranks 1/2 over SSH. Writes the launch banner into the logs. |
| `~/nidar_launch_rank0.sh` / `rank1` / `rank2` | Per-node environment (`RANK`, `WORLD_SIZE`, `MASTER_ADDR`, NCCL knobs, batch/KD overrides) then `worker_launch.py`. |
| `~/nidar_master_cfg/cluster.env` | Canonical topology and per-rank knobs sourced by the cluster launcher. |
| `~/nidar_mount.sh` | sshfs mount of the shared project tree. |
| `~/start_dashboard_w1.sh` | Standalone dashboard on port 8766. |

---

## 3. The end-to-end pipeline

Pipeline stages as the dashboard tracks them
(`_PIPELINE_STAGES` in `training_dashboard.py`):

```
Dataset merge -> Teacher training -> Teacher evaluation -> Pseudo-labelling
  -> Student training -> Rect fine-tune -> Student evaluation -> Export ONNX/NCNN
```

### Stage 0 - Data preparation (rank 0 owns all writes)

- **`download_all()`** - registers `EXTRA_DATASETS` (env `EXTRA_DATASETS`) and the
  three Roboflow sources (`insan`, `sard`, `visdrone`) under `datasets/raw/<tag>`.
  Only rank 0 downloads; other ranks just wait for the merged YAML.
- **`build_class_maps(folders)`** - reads each dataset's `data.yaml`, keeps only
  person-like class names (`KEEP_NAMES` + `--keep-names`), maps them all to class
  0, and asks for confirmation on unknown names (unless `--yes`).
- **`merge_datasets(folders)`** - rebuilds `datasets/merged/{train,valid,test}`
  with hardlinked images and unified labels, writes `data_merged.yaml` and
  per-source test YAMLs. Non-zero ranks wait on the YAML (15 s stable mtime)
  instead of writing.
- **`generate_sahi_patches()`** - extra zoomed training patches (see SAHI below),
  rank 0 only.
- **`teacher_signature(folders)`** - a hash of the dataset/class definition,
  stored as `dataset_signature.json` next to the teacher checkpoint. A teacher is
  only reused if its signature matches (or `--trust-teacher` is given).

### Stage 1 - Teacher

- `YOLO(TEACHER_CKPT or TEACHER_WEIGHTS)`; asserts 50-90M parameters.
- Trains (or resumes from `last.pt`, rejecting resumes whose checkpoint `imgsz`
  differs from the current one) with `base_train_args(...)`.
- `evaluate_all()` prints P/R/mAP for the merged val split, the test split and
  each source.

### Stage 2 - Offline pseudo-labelling

- **`build_distill_dataset(teacher, merged_yaml, device)`**: for every train
  image, run the teacher (with TTA), keep boxes above a size-dependent
  confidence threshold, reject boxes whose aspect/size is implausible
  (`is_valid_pseudo_box`) or that duplicate an existing GT box (IoU >=
  `PSEUDO_UNLABELED_IOU_MAX`), and write a new `datasets/distill` tree where each
  label file = GT boxes + accepted teacher boxes.
- **`build_distill_once()`** makes this DDP-safe: rank 0 builds; it publishes a
  `.build_done` marker and the other ranks poll for it (plain files, no
  collectives). It can reuse a previous build when the marker is newer than the
  teacher checkpoint and the label count matches.
- `--no-pseudo` skips this entirely (ablation: GT-only training).

### Stage 3 - Student

- **`build_p2_student_yaml()`** writes the custom graph: the YOLO11n backbone
  plus a P2 (stride 4) head, optionally with a P5 head (large persons at 0-5 m).
- `YOLO(yaml).load(STUDENT_WEIGHTS)` transfers the pretrained weights
  (`log_state_dict_transfer()` logs what transferred / was skipped).
- If online KD is on, `build_online_kd_callbacks(teacher_pt)` attaches the
  distillation engine (see KD below).
- The overfit guard attaches if enabled.
- `safe_train(student.train, **base_train_args(..., is_student=True))` trains
  with `IMGSZ`, `STUDENT_BATCH`, `EPOCHS`, cosine LR, warmup, mosaic and
  `close_mosaic`.
- A 20-epoch **rect fine-tune** runs afterwards with `rect=True`, `mosaic=0`.

### Stage 4 - Evaluation & export

- `compute_recall_breakdown()` - per-size-bucket recall and crowd recall.
- `export_detector()` (writes to `person_models/detector/<run>/`, default `run2`):
  - copies `student_best.pt` to `<run>/pt/`,
  - exports **ONNX** (opset 17, simplified, static, batch 1, FP32) to `<run>/onnx/`,
  - checks the ONNX output's last dimension equals `expected_candidates()`,
  - optionally builds an ORT-optimized ONNX,
  - exports **NCNN** (FP16 storage; the primary runtime for the Pi 5) to `<run>/ncnn/`,
  - writes **`pi_runtime_config.py`** and a `detector_report` JSON with the
    letterbox geometry, range feasibility and Pi recommendations.

### Stage 5 - ReID (optional)

`run_reid_pipeline()` trains an OSNet ReID model (`osnet_x0_5`, 256x128) on
Market1501-style data and exports it to ONNX/NCNN. ReID is only reliable up to
~10-15 m; above that the tracker relies on motion/IoU.

---

## 4. Cluster architecture (3 nodes, DDP)

Topology (all RTX 4070, 12 GB):

```
master 10.42.0.1  (rank 0)   enp0s31f6 -> 10.42.0.0/24 (worker1)
                            enp2s0    -> 10.42.1.0/24 (worker2)
worker1 10.42.0.2 (rank 1)
worker2 10.42.1.50(rank 2)
```

- The master bridges both subnets (`ip_forward=1`). Workers need routes to each
  other's subnet via the master - these are **not persistent** across reboots.
- The project tree is shared over **sshfs** at the same absolute path on every
  node, so all ranks execute the same source files.
- Each rank runs `worker_launch.py` -> `cluster_launch.py` -> `advance_training.py`.

### DDP mechanics

- **Rendezvous** happens through a `TCPStore` on `MASTER_ADDR:MASTER_PORT`
  (default `10.42.0.1:29500`). Rank 0 is the store server.
- `torch.distributed.init_process_group(backend="nccl", rank, world_size)` forms
  the default process group. `cluster_launch._setup_ddp` is patched so later
  training stages (teacher -> student -> rect fine-tune) reuse it instead of
  initializing twice.
- `cluster_launch._do_train` forces `world_size` from `CLUSTER_WORLD_SIZE` and
  keeps `batch_size >= world_size`.
- Ultralytics splits the configured batch across ranks (`16 // 3 = 5` per rank)
  and wraps the model in `DistributedDataParallel` (DDP).

### Sync structure (added 2026-12-20/21)

- **File-based rank report** (`worker_launch._report_epoch`): at epoch start and
  end every rank writes `output/sync/epoch<N>_rank<R>_<phase>.json` with dataset
  images, images per epoch, batches and optimizer steps, then reads its peers'
  files with a timeout. No collectives -> it can never deadlock, and it prints
  whether the ranks agree. (The printed warning can be transient if a rank reads
  before a peer rewrites its file; the JSON files are the source of truth.)
- **Epoch barrier** (`CLUSTER_EPOCH_BARRIER=1`) around validation, on by default
  in the 3-node config. It is opt-in at code level (`0` disables) because a real
  collective offset would turn it into a hang.
- **All-rank validation** (`CLUSTER_ALL_RANK_VAL=1`): every rank runs
  `validate()`; the val set is sharded via `ContiguousDistributedSampler` and
  `gather_stats()` merges the shards on rank 0. Rank-0-only standalone
  validation (`safe_val()`) instead forces `RANK`/`LOCAL_RANK` to `-1` and
  broadcasts compact metrics/errors.
- **DDP-safe final evaluation** (`cluster_launch._apply_trainer_patches()`):
  rank 0 atomically strips `last.pt`/`best.pt` to a temp file and `os.replace`s
  it, then broadcasts status via `dist.broadcast_object_list(src=0)` before
  followers load `best.pt`. This avoids the shared-sshfs `PytorchStreamReader`
  race when every node has `LOCAL_RANK=0`.

---

## 5. Code structure of `advance_training.py`

Roughly top to bottom:

1. **Imports & environment** - Roboflow inference client (API key from env),
   albumentations if present.
2. **CLI** (`_parse_cli`) - camera mode, profile, hfov, keep-names, yes,
   trust-teacher, cache (ram/disk/off), failsafe, `--no-kd`, `--no-pseudo`,
   `--dry-run`.
3. **Switches** - run detector/reid, online KD, SAHI, rect fine-tune, P2 student,
   P5 head, teacher eval, pseudo-labels, dry-run.
4. **Datasets** - `DATASETS`, `KEEP_NAMES`, `KNOWN_NON_PERSON`, `EXTRA_DATASETS`.
5. **Resolution profiles** - `RESOLUTION_PROFILES` (imgsz, FLOPs, Pi5 FPS
   estimate), `DEPLOY_PROFILE`, `DEPLOY_IMGSZ`.
6. **Paths & hyperparameters** - teacher/student weights (env-overridable), batch,
   workers, pseudo-label thresholds, KD lambdas/temperature/cadence, overfit
   guard, SAHI slicing, camera/range constants, export flags, ReID config.
7. **Utilities** - `person_px`, `range_feasibility`, `choose_cache`,
   `estimate_decoded_bytes`, `precision_kwargs`, `free_gpu`.
8. **Dataset functions** - `download_all`, `read_names`, `find_split`,
   `build_class_maps`, `teacher_signature`, `merge_datasets`,
   `generate_sahi_patches`, `report_person_size_distribution`.
9. **Geometry & model** - `letterbox_info`, `detect_strides`,
   `expected_candidates`, `build_p2_student_yaml`.
10. **Training config** - `base_train_args`, `safe_train` (failsafe retry chain).
11. **Distillation data** - `read_label_lines`, `build_distill_dataset`,
    `build_distill_once`, `_ddp_rank_world`, `_ensure_process_group`.
12. **Online KD** - `_detect_head_source_indices`, `_feature_strides_by_probe`,
    `_pair_by_effective_stride`, `detect_kd_layer_pairs`, `_head_to_scale_maps`,
    `_probe_kd_channels`, `CWDFeatureAligner`, `DistillationCriterion`,
    `build_online_kd_callbacks`.
13. **Overfit guard** - `build_overfit_guard`.
14. **Evaluation** - `print_metrics`, `evaluate_all`, `quick_val_map`,
    `compute_recall_breakdown`.
15. **Deployment** - `write_pi_runtime_config`, `check_onnx_candidates`,
    `export_detector`.
16. **Pipelines** - `run_detector_pipeline`, `run_reid_pipeline`, `main`.

Helper modules use the same style: config constants first, then small pure
functions, then the orchestration.

---

## 6. Deployment contract (ONNX / NCNN / Pi)

`pi_runtime_config.py` is generated next to the exported models and contains:

- `INPUT_H`, `INPUT_W` - network input (e.g. 576x1024) and `SCALE`, `PAD_LEFT`,
  `PAD_TOP` - the letterbox geometry,
- `STRIDES` - the Detect-head strides (e.g. `[4, 8, 16, 32]`),
- `NUM_CLASSES`, `REG_MAX` - head layout,
- `NUM_CANDIDATES` - total anchor cells across strides (checked against the
  ONNX output),
- `letterbox(frame)` - 1280x720 camera frame -> network input (never stretches),
- `boxes_to_camera(xyxy)` - network-input pixels -> camera pixels, clipped,
- `person_px_at_altitude(alt_m)` - expected person size at a given altitude.

The runtime recipe on the Pi 5: letterbox the frame, run NCNN, decode the raw
head with the given strides (or use Ultralytics' NMS), map boxes back with
`boxes_to_camera`, then track.

---

## 7. Glossary

### 7.1 Distributed training

- **DDP - Distributed Data Parallel.** PyTorch's multi-process data-parallel
  wrapper. Every process (rank) holds a full copy of the model, processes its
  own shard of the batch, and gradients are averaged across ranks with
  all-reduce before each optimizer step. Keeps the model identical on all ranks.
  Contrast: DataParallel (single process, multi-GPU, slower) and model-parallel
  (splits the model itself).
- **Rank.** The index of a process in a distributed job (0..world_size-1). Rank 0
  is conventionally the "master" - it saves checkpoints, downloads data, runs
  the dashboard.
- **World size.** Number of processes/GPUs in the job (here 3, one per node).
- **Local rank.** The process's GPU index *within its own machine* (0 here, one
  GPU per node). `LOCAL_RANK` selects the CUDA device.
- **MASTER_ADDR / MASTER_PORT.** Address of the rendezvous endpoint (rank 0) that
  every rank connects to.
- **TCPStore.** PyTorch's TCP key-value store used for rendezvous: ranks meet,
  exchange ranks/world size, and synchronize counters.
- **Backend (NCCL / Gloo).** The collective-communication library. **NCCL** =
  NVIDIA Collective Communications Library (GPU, uses CUDA/NVLink/TCP);
  **Gloo** = Meta's CPU-friendly collectives library used when no GPU is
  available.
- **Collective.** An operation that involves every rank at once and must be
  called by all of them in the same order: all-reduce, broadcast, all-gather,
  gather, reduce, barrier. The order forms the "collective sequence".
- **All-reduce.** Every rank contributes a tensor; every rank receives the
  combination (sum). Used to average gradients.
- **Broadcast.** One rank (src) sends data to all others. Used to sync EMA
  buffers, stop flags, and initial parameters.
- **All-gather.** Every rank sends its piece; every rank receives all pieces.
- **Gather / gather_object.** Rank 0 collects one object from every rank. Used
  by the validator to merge per-rank statistics.
- **Barrier.** A pure synchronization point - every rank waits until everyone
  arrives.
- **SeqNum (sequence number).** NCCL numbers every collective per process
  group. If rank A's #100 is an all-reduce and rank B's #100 is a broadcast, they
  can never match - the classic desync signature.
- **Watchdog.** A thread in ProcessGroupNCCL that aborts the job if a collective
  doesn't complete within the timeout.
- **Flight recorder.** NCCL's black box: keeps recent collectives with their
  Python stacks so a timeout dump shows what each rank was doing.
- **No-sync / gradient accumulation window.** `DDP.no_sync()` suppresses the
  gradient all-reduce for micro-batches that won't trigger an optimizer step;
  the accumulated gradients are reduced once at the step. An optimization, but
  any rank-dependent condition changes the collective count.
- **Optimizer step.** Applying the accumulated gradients (one per
  `accumulate` micro-batches).
- **Rendezvous.** The initial meeting of ranks (via TCPStore) to form a group.

### 7.2 Training & model

- **Teacher / student.** In distillation, a large accurate model (teacher)
  teaches a small deployable one (student) through its outputs.
- **KD - Knowledge Distillation.** Training the student to match the teacher's
  behavior, not just the labels.
- **Logit KD (soft targets).** Matching the teacher's class scores after a
  temperature; conveys "how confident" information the hard labels lack.
- **Temperature (tau).** Softmax divisor that softens distributions in KD.
  Multiplying the resulting KL loss by tau^2 keeps gradient magnitudes stable.
- **CWD - Channel-Wise Distillation.** Feature distillation that normalizes each
  channel spatially and matches channel distributions with a foreground mask;
  here implemented with 1x1 convolution projectors to align student channel
  counts to the teacher's.
- **DFL - Distribution Focal Loss.** YOLO's box regression loss: each box side
  is predicted as a discrete distribution over `reg_max` bins (16 here), trained
  by cross-entropy against a soft target around the true distance. DFL-KD
  matches the student's bin distribution to the teacher's.
- **BCE - Binary Cross-Entropy.** The classification loss used for objectness.
- **KL divergence.** A measure of how one probability distribution differs from
  another; `F.kl_div(log_p_student, p_teacher)` trains the student to match the
  teacher.
- **Pseudo-labelling.** Using the teacher's predictions as extra training labels
  on unlabelled (or weakly labelled) data.
- **Two-zone IoU filter.** Pseudo-labels are accepted with a looser rule for
  small persons and a stricter one for normal ones, and rejected if they overlap
  an existing GT box too much.
- **TTA - Test-Time Augmentation.** Averaging predictions over flipped/scaled
  versions of an input; improves teacher labels but costs time.
- **GT - Ground Truth.** The human-annotated labels.
- **EMA - Exponential Moving Average.** A slowly-updated shadow copy of the
  weights (`decay ~0.999`); evaluated instead of the raw model because it is
  smoother and generalizes better. Synced rank0 -> all ranks before validation.
- **Warmup.** LR (and KD weight) ramp from small to full over the first epochs.
- **Cosine LR (`cos_lr`).** LR decays along a cosine curve to `lr0 * lrf`.
- **Mosaic.** Augmentation that tiles 4 images into one, teaching context.
- **Close mosaic.** Disabling mosaic for the last N epochs so the model sees
  real image statistics before finishing.
- **Patience / early stopping.** Stop when the fitness metric hasn't improved for
  N epochs.
- **Fitness.** The scalar Ultralytics optimizes for best-checkpoint selection
  (weighted combination of mAP50 and mAP50-95).
- **Overfit guard.** This project's extra callback: watches the gap between train
  loss and validation fitness over a window of epochs and can stop training (or
  skip the rect fine-tune).
- **AMP - Automatic Mixed Precision.** Runs most ops in FP16/BF16 while keeping
  master weights in FP32; `GradScaler` rescales gradients to avoid FP16
  underflow and skips steps whose gradients overflow to inf/NaN.
- **channels_last (NHWC).** Memory format that stores channels contiguously -
  faster convolutions on modern tensor cores.
- **Rect batching.** Grouping images of similar shape so batches need no
  padding - the whole point of a rectangular network input like 576x1024.
- **Letterbox.** Resize preserving aspect ratio, then pad to the network input
  (pad value 114). `letterbox_info()` computes the scale and pads so boxes can be
  mapped back to camera coordinates.
- **Batch size / nbs / accumulate.**
  - *batch* - images per forward pass (global across ranks).
  - *nbs (nominal batch size)* - the reference batch the hyperparameters were
    tuned for (64); `accumulate = max(round(nbs / batch), 1)` micro-batches per
    optimizer step.
  - *accumulate* - gradient-accumulation steps.
- **imgsz.** Network input size; int = square, tuple = rectangular (H, W).
- **Epoch / iteration / step.** An epoch is one pass over the data; an iteration
  is one batch; a step is one optimizer update.
- **Checkpoint (`last.pt`, `best.pt`).** Saved weights; `last` for resume, `best`
  by fitness.
- **Resume.** Continuing a checkpoint with optimizer/scheduler/EMA state
  restored - only valid with compatible settings (imgsz, batch, dataset).
- **Signature gating.** `dataset_signature.json` hashes the dataset/class
  definition; a teacher is reused only if the signature matches.
- **SAHI - Slicing Aided Hyper Inference.** Tiling a large image into overlapping
  windows so small objects appear large enough to detect; the project uses x2
  zoom patches for training.

### 7.3 Architecture

- **YOLO11 / YOLO11n / YOLO11x.** Ultralytics' anchor-free detector family;
  `n` = nano (student base), `x` = extra-large (teacher).
- **Backbone / neck / head.** Backbone extracts features; neck (FPN/PAN) fuses
  multiple scales; head predicts boxes/classes per scale.
- **P2 / P3 / P4 / P5.** Pyramid levels at strides 4, 8, 16, 32. P2 is the
  small-object level added for this project.
- **Stride.** Downsampling factor: a stride-4 feature map cell covers a 4x4 input
  region, so a 4-pixel person occupies one cell.
- **FPN - Feature Pyramid Network.** Top-down pathway propagating semantics to
  higher-resolution levels.
- **PAN - Path Aggregation Network.** Bottom-up pathway complementing the FPN.
- **SPPF - Spatial Pyramid Pooling - Fast.** Pooling at several kernel sizes and
  concatenating, to enlarge the receptive field cheaply.
- **C2PSA.** Ultralytics' attention-enhanced CSP block (C2 with
  Position-Sensitive Attention) used at the end of the backbone.
- **C3k2.** Ultralytics' CSP-style feature block (a faster C3/C2f variant using
  two convolutions).
- **Detect head.** Anchor-free head that outputs per-scale classification scores
  and `4 * reg_max` box-distribution values.
- **reg_max.** Number of DFL bins per box side (16).
- **Anchor-free.** Predicts boxes directly at each cell instead of via anchors.
- **NMS - Non-Maximum Suppression.** Post-processing that removes overlapping duplicate detections.
- **max_det.** Maximum number of detections kept per image after NMS.
- **Candidates.** Total head cells = sum over strides of (H/stride * W/stride).
  `expected_candidates()` is checked against the ONNX output.

### 7.4 Metrics

- **TP / FP / FN.** True/false positives/negatives after IoU matching.
- **Precision.** TP / (TP + FP) - of the detections, how many were right.
- **Recall.** TP / (TP + FN) - of the real objects, how many were found.
- **IoU - Intersection over Union.** Overlap of predicted and GT boxes.
- **AP - Average Precision.** Area under the precision-recall curve at one IoU.
- **mAP50.** AP at IoU 0.5 (PASCAL-style).
- **mAP50-95.** AP averaged over IoU 0.5..0.95 - the strict COCO metric.
- **Fitness.** Ultralytics' selection score derived from these.

### 7.5 Export & deployment

- **ONNX - Open Neural Network Exchange.** Portable graph format; exported here
  with opset 17, simplified, static shape, batch 1, FP32.
- **opset.** ONNX operator-set version defining the available ops.
- **ORT - ONNX Runtime.** Microsoft's inference engine; used to produce an
  optimized ONNX graph.
- **NCNN.** Tencent's high-performance inference framework for mobile/embedded
  ARM devices - the primary runtime on the Raspberry Pi 5 (ARM NEON, FP16
  storage).
- **FP32 / FP16 / INT8.** Floating-point precision of weights/compute; the Pi's
  A76 has no native FP16 arithmetic, so FP16 saves memory and bandwidth, not
  compute.
- **Pi 5 / Cortex-A76.** The deployment target: Raspberry Pi 5, ARM Cortex-A76
  CPU, 4 threads recommended.
- **HFOV - Horizontal Field of View.** Camera lens angle; determines the pixel
  size of a person at a distance: `px = k * f / altitude`.
- **Range feasibility.** The startup report estimating person pixel size at 5,
  10, 20, 30, 45 m and flagging where detection becomes unreliable (<8 px is
  effectively undetectable, 12 px is the comfort target).

### 7.6 Infrastructure

- **SSHFS - SSH File System.** Mounts a remote directory over SSH so every node
  sees the same files at the same path.
- **NIC - Network Interface Card.** The network hardware (e.g. `enp3s0`).
- **MTU - Maximum Transmission Unit.** Largest packet size on a link.
- **GRO / GSO / TSO.** Generic Receive/Segmentation Offload and TCP Segmentation
  Offload - NIC features that batch packets; rarely buggy but historically
  suspected in packet-truncation issues.
- **EEE - Energy-Efficient Ethernet.** Low-power idle mode; can add wake
  latency.
- **CRC - Cyclic Redundancy Check.** Link-level error detection; CRC errors
  indicate a bad cable/port.
- **Tailscale.** A WireGuard-based mesh VPN giving every node a stable
  100.x.y.z address independent of the LAN.
- **NVML - NVIDIA Management Library.** Driver API used by `nvidia-smi` and
  PyTorch; fails if the kernel module and userspace driver versions differ.
- **Kernel module (NVRM).** The NVIDIA driver loaded into the Linux kernel; must
  match the userspace library version.
- **gdm - GNOME Display Manager.** The login manager holding the GPU for
  `gnome-shell`.
- **OOM - Out of Memory.** GPU (VRAM) or RAM exhaustion.
- **VRAM.** GPU memory (12 GB per RTX 4070 here).
- **Swap.** Disk-backed extension of RAM.
- **TF32 - TensorFloat-32.** A 19-bit tensor-core format (FP32 range, FP10
  mantissa) used for fast matmuls.
- **cuDNN.** NVIDIA's deep-learning primitive library; `benchmark=True`
  auto-tunes convolution algorithms.
- **PID.** Process identifier.
- **Systemd unit.** Linux service definition; used here to describe how a
  dashboard/guardian is kept running.
- **Preflight.** `scripts/preflight_cluster.sh`: checks package parity, driver
  parity and node connectivity before a launch.

---

## 8. Acronym quick reference (full form + meaning)

| Term | Full form | What it means here |
|---|---|---|
| AP / mAP | (mean) Average Precision | Area under the precision-recall curve; mAP averages it over classes (only `person` here) and/or IoU thresholds. |
| AMP | Automatic Mixed Precision | FP16 compute with FP32 master weights; `GradScaler` prevents underflow and skips steps with inf/NaN gradients. |
| BCE | Binary Cross-Entropy | The classification loss on the objectness/class logits in the Detect head and in the KD logit term. |
| CRC | Cyclic Redundancy Check | Link-level error detection; CRC errors imply a bad cable/port rather than a software bug. |
| CWD | Channel-Wise Distillation | Feature distillation that matches per-channel statistics between student and teacher, with 1x1 projectors and a foreground mask. |
| DDP | Distributed Data Parallel | PyTorch multi-process data parallelism: one full model copy per rank, gradients averaged by all-reduce each step. |
| DFL | Distribution Focal Loss | YOLO's box-regression loss over `reg_max` discrete bins per box side; the KD version matches student to teacher bin distributions. |
| EMA | Exponential Moving Average | A slowly-updated shadow copy of the weights (decay ~0.999) used for validation and best-checkpoint selection. |
| EEE | Energy-Efficient Ethernet | Low-power idle mode on the NIC; can add wake-up latency, so it is checked/disabled when chasing network stalls. |
| FPN | Feature Pyramid Network | Top-down neck that spreads semantic information to the high-resolution levels (P2/P3). |
| FPS | Frames Per Second | Throughput; the Pi 5 estimates (e.g. 3-5 FPS at `max_range`) are conservative and must be benchmarked on target. |
| GSO / GRO / TSO | Generic Segmentation Offload / Generic Receive Offload / TCP Segmentation Offload | NIC batching features; historically suspected of corrupting packets in this project's network debugging. |
| GT | Ground Truth | Human-annotated boxes/labels; also the GT loss versus the KD loss. |
| HFOV | Horizontal Field of View | Lens angle in degrees (75 here); with it, person pixel size is `k * f / altitude` - the basis of the range report. |
| IoU | Intersection over Union | Box overlap metric used for matching predictions to GT (matching threshold 0.5) and for two-zone pseudo-label filtering. |
| KD | Knowledge Distillation | Training the small student to imitate the large teacher's features/logits/box distributions. |
| KL | Kullback-Leibler divergence | Asymmetric distribution distance; `KL(student || teacher)` is the loss behind CWD, logit KD and DFL-KD. |
| LR | Learning Rate | Step size of the optimizer; `lr0` is the base rate, warmed up then cosine-decayed to `lr0 * lrf`. |
| mAP50 / mAP50-95 | mean AP at IoU 0.5 / averaged over IoU 0.5-0.95 | The report metrics; mAP50 is lenient, mAP50-95 is the strict COCO-style score and drives `fitness`. |
| MTU | Maximum Transmission Unit | Largest frame on a link; mismatches fragment traffic and are a classic inter-subnet problem. |
| NCCL | NVIDIA Collective Communications Library | GPU collective backend (all-reduce, broadcast, gather) over NVLink/PCIe/TCP used by DDP here. |
| NCNN | ncnn | Tencent's ARM-optimized inference framework, the primary runtime on the Raspberry Pi 5. |
| NIC | Network Interface Card | The network hardware (`enp3s0`, `enp0s31f6`, `enp2s0`); its offloads/errors matter for NCCL stability. |
| NMS | Non-Maximum Suppression | Removes overlapping duplicate boxes after decoding; capped by `max_det`. |
| NVML | NVIDIA Management Library | Driver-side API behind `nvidia-smi` and parts of torch; fails with "Driver/library version mismatch" after a driver update without a reboot. |
| ONNX | Open Neural Network Exchange | Portable model graph format; exported at opset 17, static shape, batch 1, FP32, then checked for the expected candidate count. |
| OOM | Out Of Memory | GPU (VRAM) or host RAM exhaustion; the KD code has an OOM guard that disables KD rather than killing the rank. |
| ORT | ONNX Runtime | Inference engine used to generate an optimized ONNX variant. |
| PAN | Path Aggregation Network | Bottom-up neck path complementing the FPN so shallow layers get strong semantics. |
| PID | Process Identifier | The OS process number used to identify/kill ranks (and the trap of `pkill -f` matching your own shell). |
| SAHI | Slicing Aided Hyper Inference | Tiling images into overlapping zoomed patches so tiny persons become detectable; used to generate extra training patches. |
| SPPF | Spatial Pyramid Pooling - Fast | Multi-kernel pooling block at the backbone end, cheap large receptive field. |
| SSHFS | SSH File System | Mounts the master's project tree over SSH at the same absolute path on every node, so all ranks run identical code. |
| TCP | Transmission Control Protocol | Reliable byte stream under NCCL sockets; "message truncated" errors surface at this layer when ranks disagree. |
| TF32 | TensorFloat-32 | 19-bit tensor-core format (FP32 range, 10-bit mantissa) enabled for matmuls to speed up training on RTX GPUs. |
| TTA | Test-Time Augmentation | Averaging teacher predictions over augmented views to produce cleaner pseudo-labels. |
| VRAM | Video RAM (GPU memory) | 12 GB per RTX 4070; the constraint behind batch sizes, KD chunking and cache choices. |
| YAML | YAML Ain't Markup Language | Human-readable config format for dataset descriptors and the P2 model graph. |
| nbs | nominal batch size | The reference batch (64) the hyperparameters were tuned for; `accumulate = max(round(nbs / batch), 1)`. |
| P2 / P3 / P4 / P5 | pyramid levels 2-5 | Detect scales at strides 4/8/16/32; P2 is the added small-object level, P5 keeps large persons at 0-5 m. |
| NHWC | channels-last memory format | Tensor layout with channels contiguous; `channels_last=True` speeds up convolutions on tensor cores. |
| opset | ONNX operator-set version | Defines which ONNX operators/semantics the exported graph uses (17 here). |
| reg_max | regression bins | DFL bins per box side (16); each Detect cell outputs `4*reg_max` box values plus `nc` class scores. |
| max_det | maximum detections | Cap on detections kept per image after NMS (300 for eval, `PSEUDO_MAX_DET`=888 for pseudo-labelling). |
| C2PSA | C2 with Position-Sensitive Attention | Ultralytics' attention-enhanced CSP block at the end of the backbone. |
| C3k2 | CSP block with 2 convolutions | Ultralytics' fast CSP-style feature block used across backbone and neck. |
| gdm | GNOME Display Manager | Login manager whose `gnome-shell` holds the GPU, which blocked reloading the NVIDIA modules on worker2. |
| PT | PyTorch | Framework name, and the `.pt` checkpoint extension (`best.pt`, `last.pt`). |
| TP / FP / FN | True Positives / False Positives / False Negatives | Confusion-matrix counts behind precision (`TP/(TP+FP)`) and recall (`TP/(TP+FN)`). |

---

## 9. Operational notes

- Start: `scripts/preflight_cluster.sh && bash ~/nidar_launch_cluster.sh`.
- Logs: `~/single_train.log` (rank 0), `~/worker1_train.log`, `~/worker2_train.log`,
  plus the shared `nidar_project/output/training.log`.
- Dashboard: in-process on `127.0.0.1:8766` (cluster launcher) or standalone on
  `0.0.0.0:8766` (`start_dashboard_w1.sh` / `nidar-master.service`).
- Status: **ERR-10/17/18 resolved** (2026-12-21). The epoch-tail desync was
  fixed by KD OOM guarding plus a DDP-safe `final_eval` (atomic strip on rank 0
  + broadcast status) and Ultralytics package parity across nodes. See
  `docs/CHANGES_2026-12-20_cluster_sync.md` and `docs/ERROR_LOG.md`.
  In-training validation is enabled (`CLUSTER_ALL_RANK_VAL=1`) with epoch
  barriers (`CLUSTER_EPOCH_BARRIER=1`).
- Routes between the two subnets are not persistent; re-add them after a reboot.
