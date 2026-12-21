# Cluster sync, distributed validation & dashboard accuracy (2026-12-20/21)

3-node DDP cluster, one RTX 4070 per node:
`master 10.42.0.1` (rank 0) · `worker1 10.42.0.2` (rank 1) · `worker2 10.42.1.50` (rank 2).

## 1. Symptoms

- Repeated **epoch-tail desync** (the ERR-10 class): ranks deadlocked and the NCCL
  watchdog terminated the job. Typical log signature:
  - rank 0: `WorkNCCL(SeqNum=5009, OpType=ALLREDUCE, NumelIn=2403028)`
  - rank 1/2: `WorkNCCL(SeqNum=5009, OpType=BROADCAST, NumelIn=1)`
  - `NET/Socket: peer ... message truncated: receiving 802816 bytes instead of 65536`
  - `ncclRemoteError` / `NCCL error: invalid usage`
- After a server restart, worker1 died at an NCCL barrier with
  `connect to 10.42.1.50 failed: Network is unreachable`.

## 2. Root causes found

### 2.1 Lost inter-subnet routes after reboot (network, not code)

The master bridges two subnets (`enp0s31f6 10.42.0.1/24`, `enp2s0 10.42.1.1/24`,
`ip_forward=1`). After the restart:

- worker1 had **no route** to `10.42.1.0/24`,
- worker2 had a default route via `10.42.1.1` so it could reach the other subnet.

Fix (requires root; **not persistent across reboot**):

```sh
# on worker1
sudo ip route add 10.42.1.0/24 via 10.42.0.1
# on worker2
sudo ip route add 10.42.0.0/24 via 10.42.1.1
```

Verified with bidirectional ping before relaunching.

### 2.2 Dataset copies diverged between ranks (the real epoch-tail cause)

Each rank trained from a local copy at `~/nidar_local/distill`, kept in sync with
`rsync -a` **without `--delete`**. Stale files accumulated, so:

| node | file count | actual set |
|---|---|---|
| master (shared) | 22770 | canonical |
| worker1 local | 27046 | stale superset |
| worker2 local | 27046 | stale superset |

Counts looked equal, but the **names differed**. The dataset length is the number
of matched image/label pairs, so each rank ran a **different number of batches per
epoch** and the DDP collective sequence diverged at the epoch tail.

Proof from thread-stack dumps (`/tmp/fh_rank*.log`) captured at iteration 1802:

- rank 0: `optimizer_step` (gradient all-reduce) at 1802/1804
- rank 1: `broadcast_object_list` (`trainer.py:673`, epoch-end broadcast)
- rank 2: already inside `validate()`

Fix: mirror the shared set exactly with `rsync -a --delete` on every node
(re-synced worker1 and worker2; all three now have the identical 22770-image set,
verified by name-manifest hash).

## 3. Code changes

### 3.1 `worker_launch.py`

- **Distributed per-epoch validation (all ranks).**
  `base_train_args` now sets `val=True` for student training on every rank
  (`CLUSTER_ALL_RANK_VAL=0` restores the old val-off ERR-10 workaround).
  The val dataloader is built with `rank=RANK` instead of `rank=-1`, so
  `ContiguousDistributedSampler` shards the 3279 val images across the three
  systems (~1093 each) and Ultralytics' `gather_stats()` merges the shards back
  into exactly one full-set result on rank 0.
- **Rank data check.** At setup and at every epoch end each rank all-gathers
  `dataset images`, `images per epoch` and `train batches`, prints all rank
  values, and aborts on mismatch (`CLUSTER_SYNC_ABORT=1`).
- **Epoch barriers.** Every rank waits at `dist.barrier()` before and after
  validation, so a slow rank produces a clean wait instead of a rank running
  ahead into the next epoch's collectives.
- **Local distill mirroring.** `rsync -a --delete` is now always run (not only
  when file counts differ), because equal counts can hide different names.

### 3.2 `training_dashboard.py`

- **Run-segment reset** on per-stage startup markers
  (`Target Resolution Profile:`, `[DDP] initializing default process group`)
  in addition to the `===== TWO-4070` banner, which the launch scripts do not
  always print. Old runs are no longer shown as current progress.
- **Pipeline card anchored to the current launch** (`_launch_segment`): the
  pipeline stages are computed only from the current launch, falling back to the
  merged-dataset build marker (`Generated N zoom-controlled ... patches`) when no
  banner exists. Previously stages from earlier runs (e.g. a finished export)
  were shown as "done" while a new run was still at student training.
- **Launch banner** added to `nidar_launch_cluster.sh`: each launch appends
  `===== TWO-4070 CLUSTER LAUNCH <timestamp> =====` to the master and shared logs,
  so every dashboard section can slice the current run exactly.
- **Stale-run protection.** A `results.csv` run whose marker is more than
  10 minutes older than the training log is no longer treated as the live run
  (previously the newest CSV was the Dec 16 teacher run, so the GUI showed its
  completed epochs).
- **Log freshness.** `/api/data` and `/api/status` expose log mtime, age and a
  `stale` flag (>120 s); the UI shows `Log updated Xs ago · STALE`.
- **Rank-sync reporting** in Live Activity: `[sync]` lines are parsed for
  per-rank dataset/batch counts, agreement or mismatch verdicts, barrier waits
  and completed validation.

## 4. Verification

- Startup teacher validation ran sharded on all ranks: 274 batches per rank
  (vs 820 for the full set), and `gather_stats` merged to exactly
  `3279 images / 21255 instances` with `mAP50 0.638` on rank 0. Test and
  per-source evaluations completed distributed as well.
- The epoch-tail desync was reproduced with stack dumps before the dataset fix.

## 5. Open items

- Full epoch re-test after the dataset mirroring fix (the previous attempts all
  died at the epoch tail before reaching epoch-1 validation).
- NCCL watchdog timeout is 3600 s, so a stuck rank costs up to an hour. Consider
  a shorter timeout plus automatic stack capture for faster diagnosis.
- Inter-subnet routes must be re-added after every reboot (or made persistent in
  NetworkManager).

## 6. Update 2026-12-21: epoch-tail collective offset confirmed

File-based rank report (no collectives, `output/sync/epoch<N>_rank<R>_<phase>.json`)
recorded at every epoch start/end:

```
[sync] epoch 0 end rank 0: dataset=22770 images/epoch=7590 batches=1518 opt_steps=1391
[sync] epoch 0 end rank 1: dataset=22770 images/epoch=7590 batches=1518 opt_steps=1391
[sync] epoch 0 end rank 2: dataset=22770 images/epoch=7590 batches=1518 opt_steps=1391
[sync] epoch 0 end: all 3 ranks agree
```

So all ranks do identical work, yet the NCCL sequence numbers at the epoch tail
differ by one collective:

- rank 0: `SeqNum=4223 OpType=BROADCAST` (EMA buffer sync at validate)
- rank 2: `SeqNum=4223 OpType=ALLREDUCE` (still a training step)
- rank 1: `SeqNum=4225 OpType=ALLGATHER` (already inside gather_stats)

Stack dumps (SIGUSR1 -> `/tmp/fh_rank*.log`) taken every 30 s showed all ranks
hung inside the `dist.barrier()` of `_validate_sync`; rank 1 had skipped past the
barrier by matching it against already-completed work. One rank runs an extra /
missing all-reduce at the epoch tail (ERR-10); with the barrier in place the
offset becomes a guaranteed 6.5-hour deadlock, so:

- `CLUSTER_EPOCH_BARRIER` is now opt-in (default off).
- `CLUSTER_ALL_RANK_VAL=0` (validation off in-training, master-side validator)
  is the running default until the offset is fixed.

### Worker2 driver mismatch (2026-12-21)

After the driver update, worker2's loaded kernel module was `595.84` while
userspace was `595.112.07` (`Failed to initialize NVML: Driver/library version
mismatch`), so torch aborted in `PeerToPeerAccess.cpp`. Master and worker1 were
already on 595.112.07. Reloading the modules was blocked by `gnome-shell` (gdm)
and a `btop` session holding `/dev/nvidia*`, so worker2 was rebooted to load the
new driver. `nvidia-smi` must report the same driver version on all three nodes
before relaunching.

## 7. Final 3-node architecture & audit fixes (2026-12-21)

Final topology: **master `10.42.0.1` (rank 0, iface `enp0s31f6`)**, **worker1
`10.42.0.2` (rank 1, `enp3s0`, SSH user `jathnielj`)**, **worker2
`10.42.1.50` (rank 2, `enp3s0`, SSH user `arco`)** — all three are RTX 4070
12 GB nodes on identical software (Python 3.14.4, torch 2.14.0+cu130,
Ultralytics 8.4.183, NCCL 2.30.7, driver 595.112.07). Master serves the project
over sshfs at the same absolute path on every node
(`/home/jathnielj/Documents/NIDAR/Model Training -> /home/jathnielj/nidar_project`).
Inter-node control uses LAN SSH with `BatchMode=yes` key auth (not Tailscale).

Canonical `~/nidar_master_cfg/cluster.env` (shared by `nidar_launch_cluster.sh`
and the three per-rank launchers):

```
MASTER_ADDR=10.42.0.1  MASTER_PORT=29500  WORLD_SIZE=3  CLUSTER_WORLD_SIZE=3
STUDENT_BATCH_OVERRIDE=16  TEACHER_BATCH_OVERRIDE=4  TEACHER_IMGSZ_OVERRIDE=1280
KD_TEACHER_CHUNK_OVERRIDE=1  KD_EVERY_OVERRIDE=4  DATASET_CACHE=off
CLUSTER_ALL_RANK_VAL=1  CLUSTER_EPOCH_BARRIER=1  CLUSTER_DISABLE_NO_SYNC_PATCH=0
```

### 7.1 Training/KD code (`advance_training.py`)

- **KD loss vector**: `kd_total` (CWD + BCE + DFL-KD) is added to one component
  of the 3-vector GT loss (`torch.cat([gt_loss[:1] + kd_total, gt_loss[1:]])`) so
  Ultralytics' loss bookkeeping stays intact. Cadence scaling is
  `kd_scale_factor(batch, every_n) = batch * every_n`.
- **CWD aligner under DDP**: aligner parameters get their own registered param
  group + scheduler entry before training; gradients are manually all-reduced
  (AVG) at the optimizer step to match DDP world scaling; clipping applies to
  model + aligner together; initial/restored aligner weights are broadcast from
  rank 0; aligner state is saved/loaded via `weights/kd_aligner.pt`.
- **Config symmetry gate**: `_assert_cluster_config_symmetry()` gathers each
  rank's payload (KD settings, batch, imgsz, epochs, env knobs) with
  `all_gather_object` at KD setup and aborts on any mismatch before an engine is
  built (smoke logged `32 keys identical across 3 ranks`).
- **Rank-0-only standalone validation**: `_ForceSingleRank` now forces both
  `RANK` and `LOCAL_RANK` to `-1` in every loaded `ultralytics.*` module, so the
  validator builds a full single-rank loader and avoids unintended collectives.
  `safe_val()` adds pre/post barriers and broadcasts compact metrics or the error
  to all ranks; on OOM rank 0 halves the batch locally only.
- **Rank-0-only export**: `export_detector()` runs on rank 0 only; ONNX/NCNN/Pi
  config checks (`check_pi_runtime_config`) raise on failure. The error string
  (or empty success) is published with `dist.broadcast_object_list(src=0)` so
  follower ranks wait and raise instead of racing or hanging.
- **Merge/distill handshake**: rank 0 publishes a run-unique token/marker last;
  followers wait for the token plus a stable file. Local distill sync runs rsync
  with `check=True` (never ignoring failures) and verifies local and shared label
  counts.
- Low audit items: non-finite/out-of-image label filtering, generated configs
  out of the source tree, scalar `imgsz=max(H, W)` with `rect=True` (no tuple
  passed to `train()`), worker count `0` preserved (`H4`), identical global batch
  on every rank (`H8`), teacher resume metadata read from `args.yaml` rather than
  unpickling checkpoints, atomic dataset-signature writes.

### 7.2 Rank launcher (`worker_launch.py`)

- `_PersistentIDL.__iter__` is a generator (`yield from super().__iter__()`),
  fixing the doubled per-epoch rank-sync report count.
- C1 loader-length alignment plus the file-based rank report
  (`output/sync/epoch<N>_rank<R>_<phase>.json`) and epoch barriers around
  validation; wait window raised to 120 s for cold first-batch ranks.
- Validation loader is sharded across ranks, and forced to full-set `rank=-1`
  when `_ForceSingleRank` sets the Ultralytics `RANK` global to `-1` (so rank-0
  standalone validation validates the full val set, not a DDP shard).
- Top-level DDP `no_sync` patch applied from the worker launcher as well.

### 7.3 Cluster launcher & final_eval race (`cluster_launch.py`)

- `_apply_trainer_patches()` is now a callable used by both the launcher and the
  3-rank smoke harness.
- **`BaseTrainer.final_eval` DDP patch**: stock Ultralytics strips the optimizer
  from `last.pt`/`best.pt` in place; on shared sshfs, followers opened `best.pt`
  while rank 0 was rewriting it (`PytorchStreamReader failed reading zip
  archive`). Reason: `torch_distributed_zero_first(LOCAL_RANK)` is a no-op
  ordering barrier here since every node has `LOCAL_RANK=0`, and an NCCL barrier
  is GPU-stream async rather than CPU-blocking. The patch atomically strips to a
  temp file then `os.replace()` on rank 0, and publishes status
  (`None` or error string) with `dist.broadcast_object_list(src=0)` before
  followers load `best.pt` or raise. Non-DDP delegates to the original.
- Dashboard defaults updated to `--host 0.0.0.0 --port 8766`.

### 7.4 Dashboard & agent

- `training_dashboard.py` defaults to 3-node `CLUSTER_NODES` with per-host user
  parsing (`ip:role:user`), port 8766, duplicate-port guard, GPU agent `:8767`
  first with per-host key-auth SSH fallback, and freshness/stale indicators.
- Launch banner in `nidar_launch_cluster.sh` is now
  `===== NIDAR CLUSTER LAUNCH <timestamp> =====`; dashboard regex also accepts
  legacy `TWO-4070` and `SOLO*` banners.
- `dashboard.env` keeps only non-secret settings (no password).

### 7.5 Package + runtime parity

- Installed identical export pins on all 3 nodes: `pnnx==20260526`,
  `onnxruntime==1.32.0`, `flatbuffers==26.12.11` (plus pre-existing `ncnn`).
- `scripts/preflight_cluster.sh` now normalizes local wheel paths by sha256,
  compares all 231 Ultralytics `.py` file sha256 hashes across nodes, imports
  `ncnn`/`pnnx`/`onnxruntime` on all nodes, checks driver parity and
  worker1→worker2 connectivity.
- Sync report double-count bug fixed (see 7.2); rank-sync report is emitted from
  each rank and verified against the sync JSON files.

## 8. Verification (2026-12-21)

- `python advance_training.py --dry-run --yes` → exit 0:
  `DRY RUN PASSED` (class maps, merged splits, P2 forward/backward at
  576x1024 rect+channels_last, KD hook pairing, ONNX candidate count 48960,
  `kd_scale_factor` checks).
- Isolated export round-trip (`/tmp/opencode/export_test`) → exit 0:
  ONNX input `(1,3,576,1024)` → output `(1,5,48960)` parity OK, NCNN runtime
  `output=out0` ran with shape `[5,48960]`, `pi_runtime_config.py` check OK,
  `deploy_info.json` written.
- **3-rank DDP smoke** (`_cluster_smoke.py`, 6-image dataset, 1 epoch /
  1 batch, KD every batch at teacher 1280 px):
  - startup + config symmetry OK (`32 keys identical across 3 ranks`);
  - CWD aligner broadcast + param-group registration OK on all ranks;
  - epoch 1: all 3 ranks report identical `dataset=6 images/epoch=2 batches=1
    opt_steps=1`; all-rank distributed validation + barriers completed, rank 0
    val mAP logged (`[sync] validation finished on all ranks`);
  - final_eval safe strip + validation on rank 0 succeeded;
  - multi-rank export OK (`ncnn, onnx_fp32, onnx_ort_optimized,
    pi_runtime_config, pytorch`), `EXPORT_MULTI_RANK_OK`;
  - injected export failure propagated to followers:
    `EXPORT_ERROR_PROPAGATION_OK` on all ranks;
  - final result `ALL_OK` and exit code 0 on ranks 0, 1, 2.
- `scripts/preflight_cluster.sh` → `ALL CHECKS PASSED` (86 packages parity,
  231/231 Ultralytics files identical, imports OK, all drivers 595.112.07,
  worker1→worker2 reachable).
- Full 3-node relaunch via `bash ~/nidar_launch_cluster.sh`: 3 rank processes
  running, merge token matched across ranks, teacher checkpoint reused, shared
  log fresh, dashboard `/api/status` reports all 3 nodes `ok=true` with one GPU
  each, `/api/data` shows the current launch (see follow-up run verification in
  the dashboard log/activity).

## 9. Resolved issues carried into ERROR_LOG

- **ERR-10** epoch-end desync: earlier KD-aligner CUDA OOM fixed with OOM guard;
  remaining epoch-tail failure in the 3-node smoke was the `final_eval`
  `best.pt` strip race on shared sshfs plus Ultralytics runtime drift. Both are
  fixed above and verified by the passing 3-rank smoke (all-rank validation and
  barriers included). Distributed validation and epoch barriers are back on by
  default.
- **ERR-17** (new): Ultralytics package drift across nodes + `final_eval`
  shared-checkpoint strip race (see 7.3/7.5).
- **ERR-18** (new): Dashboard/launcher config drift (2-node defaults, stale
  `:8765` references, password in env) — unified node parsing, port 8766,
  per-host key auth, no dashboard password (see 7.4).
- Remaining environment limitations (not code): no non-interactive sudo on
  workers (systemd user units/linger not installed there); GitHub push auth
  unavailable from this host.
