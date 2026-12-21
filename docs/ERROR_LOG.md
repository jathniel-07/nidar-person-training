# NIDAR Training — Error & Incident Log

**Cluster (current, 2026-12-21):** 3-node DDP — master `10.42.0.1` (rank 0, RTX 4070 12 GB),
worker1 `10.42.0.2` (rank 1, RTX 4070 12 GB, user `jathnielj`), worker2 `10.42.1.50`
(rank 2, RTX 4070 12 GB, user `arco`). Master serves the project over sshfs at the same
path on every node (`/home/jathnielj/Documents/NIDAR/Model Training -> /home/jathnielj/nidar_project`).
**Software:** Python 3.14.4 · PyTorch 2.14.0+cu130 · Ultralytics 8.4.183 ·
NCCL 2.30.7 · NVIDIA driver 595.112.07 · Ubuntu 26.04 · 14 GB RAM per worker.
**Period covered:** 15–21 Dec 2026 (teacher epochs 38–66, first student attempts, 3-node smoke/relaunch).
**Status key:** ✅ FIXED & VERIFIED · 🔧 FIXED, MONITORING · 🟠 OPEN / UNDER INVESTIGATION

## Summary table

| ID | Error | Stage | Root cause | Status |
|---|---|---|---|---|
| ERR-01 | Kernel OOM-kills a rank during validation | Teacher epoch 39 val | Ultralytics doubles val workers (`workers*2`) on top of resident train workers; 14 GB RAM exceeded | ✅ |
| ERR-02 | Rank 0 hangs 3 h after worker2 reboots mid-epoch | Teacher epoch 42 | Peer death → NCCL watchdog timeout (10800 s) | 🔧 (guardian) |
| ERR-03 | GUI shows worker2 offline/blank | Dashboard | Worker1 `nft` FORWARD REJECT (NM shared mode) + GPU agent down | ✅ |
| ERR-04 | `nvidia-smi` NVML mismatch; `model.to(cuda)` asserts | Worker2 | Userspace driver 595.112 vs kernel module 595.84 after apt upgrade, no reboot | ✅ |
| ERR-05 | Pseudo-label build races between ranks | Distill | Both ranks `rmtree`+rebuild shared `datasets/distill` | ✅ |
| ERR-06 | Second `train()` in-process impossible | Student start | `init_process_group` twice → `ValueError`; Ultralytics never destroys the group | ✅ |
| ERR-07 | Standalone `model.val()` crashes pre-training | Teacher eval (trust path) | Validator calls `dist.get_world_size()` on an uninitialized group (RANK env set, no train ran) | ✅ |
| ERR-08 | Rank1 `FileNotFoundError: data_merged.yaml` | Rank1 startup | Rank0 `rmtree`s rebuilt `datasets/merged` while rank1 arrives | ✅ |
| ERR-09 | KD callback `AttributeError: 'DistributedDataParallel' object has no attribute 'model'` | Student start | Callback assumes unwrapped model; DDP hands it the wrapper | ✅ |
| ERR-10 | Epoch-end collective desync / validation transition failures | Student epoch 1 → val | Kills traced through KD aligner CUDA OOM at epoch tail, then `final_eval` shared-checkpoint strip race + Ultralytics package drift. Fixed with KD OOM guard, atomic strip + broadcast handshake, package parity; verified 3-rank smoke epoch-1 val | ✅ |
| ERR-11 | Rate fluctuations + ~20 s stalls; stall window 10 img/s | Student epoch 1 | sshfs JPEG reads (~35 MB/s), RAM/swap thrash, KD bursts, dense batches | 🔧 |
| ERR-12 | RAM OOM at epoch-1 validation spawn (batch16 + disk cache) | Student epoch 1 val | 8+8 workers + `.npy` cache + 9.6 GB main RSS on 14 GB node | ✅ (mitigated) |
| ERR-13 | Guardian kills a healthy starting run (false GPU_IDLE) | Guardian v1 live test | GPU-idle/stall rules fire during merge phase; `kill_leftovers` was model-selectable | ✅ |
| ERR-14 | Bind-mounting a local copy over sshfs fails | Speed optimisation | Kernel refuses bind mount onto a FUSE subdirectory | ✅ (workaround) |
| ERR-15 | GitHub/Ollama downloads die (TLS/DNS timeouts) | Tooling on master | Master's flapping IPv6 route + DNS timeouts to github.com / R2 | 🔧 |
| ERR-16 | Orphaned dataloader workers survive crashes | Post-crash cleanup | SIGKILLed mains leave forkserver/spawn workers holding GPU contexts | 🔧 |
| ERR-17 | `final_eval` checkpoint race + Ultralytics drift across nodes | 3-rank smoke / epoch tail | Rank 0 stripped `last.pt`/`best.pt` in place while followers loaded `best.pt` over sshfs; `LOCAL_RANK=0` on every node made the zero-first barrier ineffective; package files differed between nodes | ✅ |
| ERR-18 | Dashboard/launcher config drift | Dashboard & launch | Stale 2-node node list, `:8765` defaults, password in env, SSH parsing without per-host users | ✅ |

---

## ERR-01 — Validation RAM OOM (teacher epoch 39) ✅

- **Symptom:** kernel `Out of memory: Killed process … (python)` on worker2 during
  epoch-39 validation; rank0 then hung in NCCL; epoch-39 checkpoint never saved.
- **Evidence:** dmesg OOM at val spawn; 10 train workers resident + Ultralytics
  `build_dataloader` uses `workers * 2` for the validation loader → 30 processes on a
  14 GB node.
- **Fix:** patch the venv on both workers (`models/yolo/detect/train.py:100`):
  `workers * 2 → workers` (marker `_cluster_val_workers_patch`, backup kept, compiles);
  worker2 dataloader workers 10 → 8.
- **Prevention:** any val-param change must respect `train_workers + val_workers` RAM
  on 14 GB nodes; swap added later (ERR-12).

## ERR-02 — Peer reboot → 3-hour watchdog hang ✅/🔧

- **Symptom:** worker2 rebooted ~18:07 mid-epoch-42 (cause not retained in logs —
  previous-boot journal shows memory-pressure kills, no panic). Rank0 froze at batch
  1,930; elapsed jumped 9:51 → 3:09:52 when the 10800 s NCCL watchdog fired at 21:05.
- **Workaround used:** detect via GPU-idle + log staleness, reconfigure the rebooted
  worker (route/sshfs/GPU lock), relaunch both ranks from `last.pt`.
- **Permanent mitigation:** systemd persistence units (`nidar-cluster`, `nidar-mount`)
  restore route/mount/clocks/governor automatically; the local-AI guardian (ERR-13
  section) now detects dead ranks in ~2 min instead of 3 h.

## ERR-03 — GUI cluster panel wrong for worker2 ✅

- **Symptoms (two):** (a) worker2 row errored `Connection refused` from the master
  dashboard; (b) later the row was blank.
- **Causes:** (a) NetworkManager shared-mode `REJECT` rules in worker1's
  `ip filter FORWARD` chain for the interconnect segment (1.79M packets / 7.7 GB
  rejected) blocked routed SSH/HTTP master→worker2 — earlier nft attempts had syntax
  errors and never landed; (b) worker2's `nvidia-smi` broken by ERR-04, so its GPU
  agent returned no GPUs.
- **Fix:** insert FORWARD accepts at chain top (`enp2s0→enp0s31f6` tcp/22 + tcp/8767 +
  established/related back); run `gpu_agent.py` on worker2; agent gained a torch
  fallback (`torch.cuda.mem_get_info`) for NVML failures. Verified via
  `/api/status` (all nodes `ok=True`) and direct SSH/agent probes.
- **Note:** the `:8765` dashboard served from worker1 has a stale baked-in node list;
  the supported GUI is `:8766` on the master.

## ERR-04 — NVIDIA driver/userspace NVML mismatch ✅

- **Symptoms:** `Failed to initialize NVML: Driver/library version mismatch
  (NVML library version: 595.112)`; later
  `RuntimeError: NVML_SUCCESS == … PeerToPeerAccess.cpp:83` on `model.to('cuda')`
  during pseudo-label/eval predict paths. Training itself (torch CUDA) unaffected.
- **Cause:** apt upgraded userspace to 595.112.07; kernel module stayed 595.84;
  `/var/run/reboot-required` present.
- **Fix:** reboot worker2 (module now 595.112.07, `nvidia-smi` + predict verified);
  gpu_agent torch fallback as interim tolerance. **Lesson:** after any NVIDIA driver
  upgrade, reboot before trusting `nvidia-smi`-based tooling.

## ERR-05 — Pseudo-label (distill) build race ✅

- **Bug:** every rank called `build_distill_dataset()`, which `rmtree`s and recreates
  the shared `datasets/distill` — rank1 could delete the tree rank0 was writing
  (`FileNotFoundError`) or collide in `mkdir` (`FileExistsError`).
- **Fix:** `build_distill_once()` in `advance_training.py` — only rank 0 writes;
  it publishes a run-unique token marker (broadcast when a process group exists,
  mtime handshake otherwise); other ranks poll (≤6 h) and reuse the same YAML.
  Later hardened with a **reuse shortcut**: rank0 skips the ~28 min rebuild when
  marker+YAML exist, label count equals the merged-train count, and the marker is
  newer than the teacher checkpoint (delete `datasets/distill/` to force rebuild).
- **Verified live:** `rank 1: waiting for rank 0…` → `rank 0 finished → published
  marker` → `rank 1: dataset ready`; reuse path taken on subsequent relaunches.

## ERR-06 — Second `train()` in one process (student could never start) ✅

- **Bug:** teacher → student → rect-FT are sequential `train()` calls in one process.
  PyTorch 2.14 raises `ValueError: trying to initialize the default process group
  twice!` (reproduced in isolation), and Ultralytics never calls
  `destroy_process_group`.
- **Fix:** `cluster_launch.py` wraps `BaseTrainer._setup_ddp`: if a group with the
  same world size already exists, stub `init_process_group` to a no-op for the
  duration of the original setup (device/accelerator setup still runs), then restore
  it. Mismatched world size is a hard error.
- **Verified:** student trainings since then log
  `[Patch] _setup_ddp: reusing the existing default process group`.

## ERR-07 — Standalone validation on an uninitialized process group ✅

- **Symptom:** with `--trust-teacher` (teacher training skipped), the first
  `evaluate_all()` crashed: validator `gather_stats()` → `dist.get_world_size()` →
  `ValueError: Default process group has not been initialized`.
- **Cause:** Ultralytics derives `RANK` from `WORLD_SIZE` env (set by the launcher),
  so the validator always takes the DDP path — but no `train()` ever created the group.
- **Fix:** `safe_val()` calls `_ensure_process_group()` first: initializes the default
  group from launcher env (NCCL, rank/world from `RANK`/`WORLD_SIZE`, 3 h timeout)
  when multi-rank env is present and no group exists. Both ranks rendezvous there by
  construction (same pipeline stage), and later `train()` reuses it via ERR-06's patch.
- **Verified:** teacher eval completes (val mAP50-95 0.327 reproduced across relaunches).

## ERR-08 — Rank1 races rank0's merged-dataset rebuild ✅

- **Symptom:** rank1 died at `compute_recall_breakdown`:
  `FileNotFoundError: …/datasets/merged/data_merged.yaml`.
- **Cause:** rank0 `rmtree`s and rebuilds `datasets/merged` at startup; rank1's stub
  `merge_datasets()` returned immediately with paths that were mid-rebuild.
- **Fix:** rank1 stub now waits until `data_merged.yaml` **and** all per-source YAMLs
  exist and are mtime-stable for 15 s (the real merge writes YAMLs only at its end),
  with a 1 h timeout. No collectives involved (plain file polling).

## ERR-09 — KD callback assumes an unwrapped model ✅

- **Symptom:** student start crashed both ranks:
  `AttributeError: 'DistributedDataParallel' object has no attribute 'model'`
  at `detect_kd_layer_pairs(trainer.model, …)` (`advance_training.py`, KD callback).
- **Cause:** under DDP the trainer hands callbacks the DDP wrapper (`.module`);
  all `.model[...]` accesses, hook registration, `init_criterion()` and the
  `criterion` assignment must target the unwrapped `DetectionModel`. Setting
  `.criterion` on the wrapper would silently not take effect in the wrapped module's
  `loss()`.
- **Fix:** `_unwrap_ddp()` helper used in the KD callback (pair detection,
  `init_criterion()`, criterion assignment, teardown) plus defensively inside
  `_detect_head_source_indices()` and `_feature_strides_by_probe()` (probe also avoids
  DDP collectives). Verified against a fake-DDP-wrapped real YOLO11n: identical head
  indices `[16, 19, 22]` and strides wrapped vs bare; live run logs
  `Engine attached with 3 feature-pair(s)`.

## ERR-10 — Epoch-end collective desync (SeqNum 3965) ✅ RESOLVED (21 Dec 2026)

- **Symptom (every student attempt, all configs):** epoch 1 trains fully, then at the
  epoch→validation transition the ranks desync permanently and die with NCCL
  watchdog errors. No epoch has ever completed validation; `results.csv` for the
  student has never been created. Guardian restarts reproduced the identical crash
  every ~40 min overnight (41 logged executions on 16–17 Dec).
- **FlightRecorder evidence (attempt of 17 Dec):**
  - Both ranks completed 3,964 collectives in lockstep.
  - Rank1's #3965 = `BROADCAST(16)` from `trainer.validate()` (`trainer.py:942`,
    EMA-buffer sync loop: `for buffer in self.ema.ema.buffers(): dist.broadcast(…)`);
    rank1 raced ahead enqueueing up to #4252 (all EMA broadcasts, async).
  - Rank0's #3965 = `ALLREDUCE(2403028)` (gradient sync), then #3966/#3967, then
    **silence for the full 600 s timeout** — rank0 never reached `validate()`.
  - Net error on rank1: `message truncated: receiving 1048576 bytes instead of 65536`
    (proxy size-mismatch detection), then `ncclInvalidUsage` abort; rank0 follows
    with `ncclRemoteError` (peer exited). Forkserver `UnpicklingError: pickle data
    was truncated` on both ranks is a *downstream effect* of the watchdog abort
    (val-worker spawn interrupted), not the cause.
- **Ruled out with evidence:** kernel/systemd OOM (no new kills in dmesg/journal;
  `/dev/shm` 0–1%; FD count ~16 vs limit 1024); loader-length asymmetry (22,770
  images+labels identical on master and both local copies); NaN-recovery (broadcast-
  synced in Ultralytics, and no-ops at epoch == start); OOM-retry (re-raises in DDP,
  `RANK != -1`); overfit guard (no collectives, inactive before epoch 30);
  KD criterion in validation (returns GT-only loss when `student_model.training`
  is False); NIC hardware alone (EEE off + GRO/GSO/TSO off + MTU 1500 applied on
  both workers after — crash persists identically).
- **Working interpretation:** exactly one collective-count divergence inside epoch 1
  (rank1 skips one, or rank0 performs one extra), invisible until the epoch-end
  transition because the no_sync patch only syncs on optimizer steps and the partial
  final accumulate window runs unsynced on both ranks. Prime suspects: warmup
  `accumulate` ramp interaction with the no_sync patch at the final partial window,
  or the KD aligner optimizer registration changing step behaviour on one rank.
- **Diagnostics in progress:** FlightRecorder attempt (this capture); **bisect
  attempt with online KD disabled** (`DISABLE_KD=1` in `worker_launch.py`) launched
  17 Dec — if epoch 1 passes, KD is implicated; if it crashes identically, the
  accumulate/no_sync pattern is. Next levers if needed: skip EMA broadcasts in
  `validate()` (monkeypatched), align accumulate across ranks explicitly.
- **Bisect 1 result (17 Dec, KD OFF):** crashes identically — same SeqNum 3965,
  same stack (`validate()` EMA broadcast `trainer.py:942`, rank1 ahead; rank0
  stuck after #3967 for the full 600 s timeout). **KD exonerated.**
- **Bisect 2 result (17 Dec, no_sync patch OFF, KD ON):** got *further* — both
  ranks passed the EMA broadcasts (SeqNum 3965 → 4255, ≈290 buffers) and diverged
  inside validator `gather_object` (`val.py:315`), with the **other** rank lagging
  this time (rank1 stuck at #3967, rank0 waiting at gather #4255). Train-loop
  collective counts therefore match with the patch off; the lagging rank stalls
  >600 s somewhere in the epoch tail / validation entry, alternating sides by
  attempt (load-dependent), which is why the *first* mismatched collective
  (EMA broadcast vs grad allreduce) appeared at 3965 with the patch on.
- **Bisect 3 (persistent dataloader workers):** identical crash at the
  validator gather (SeqNum 4255, rank1 lagging at #3967). Per-epoch worker
  respawn exonerated as the sole cause.
- **Bisect 4 (validation loader `workers=0`, in-process val):** identical crash.
  Val-worker spawn fully exonerated — even with no spawn at all, the lagging
  rank stalls >600 s before reaching validation while its peer waits in
  `gather_object`.
- **Faulthandler captures:** SIGUSR1 dumps captured the *fast* rank progressing
  normally through validation (NMS postprocess), and one slow-but-recovering
  forkserver spawn handshake during teacher eval (`answer_challenge →
  recv_bytes`, validator `_get_iterator`). Shared-log interleaving of two
  simultaneous dumps garbled the lagging rank's epoch-end stack (capture
  lessons: trigger only on the final-batch line; read per-rank logs). The
  lagging rank's silence is *inside* the train-loop tail — no collectives
  enqueued for 600 s — consistent with a dataloader `next()` block
  (starved/dead worker under RAM pressure) or iterator teardown at the
  epoch boundary.
- **Current workaround (running):** per-epoch validation **disabled for the
  student stage** (`worker_launch.py` wraps `base_train_args` → `val=False`
  when `is_student`), so epochs run back-to-back with no epoch→val transition.
  Checkpoints still save every epoch; validation + overfit guarding moved to
  the **master node**: `guardian/master_validator.py` snapshots each epoch
  checkpoint and evaluates it on the master laptop's idle GPU (full
  P/R/mAP50/mAP50-95 on the val split), tracks the best epoch, and applies the
  guard (train falling + val mAP falling, window 4, from epoch 30) as alerts.
  Results surface in the dashboard's "Master Validation & Overfit Guard" panel.
  Faulthandler remains armed with a stall-triggered watcher (SIGUSR1 when the
  log goes stale >150 s mid-training) to capture the lagging rank's stack if
  any hang remains. Success criterion: epoch-2 lines appear. Permanent fix
  still targets the transition itself once the stack is captured cleanly.
- **Optimiser note (17 Dec):** the val-off + no_sync-off attempt measured only
  ~14.6 img/s sustained in a stall window (~36 img/s epoch average, 63 img/s
  best bursts at batch 16). The current running config therefore restores the
  no_sync patch (its collective counts were proven lockstep through the train
  loop; the patch-off crash merely moved to the gather), raises the student
  global batch to 32 (16/rank), KD teacher chunk to 8, and raises the NCCL
  watchdog timeout to 3600 s (`NCCL_TIMEOUT_S`) so slow-but-alive ranks are
  not killed at the old diagnostic 600 s. Guard-env semantics note:
  `CLUSTER_DISABLE_NO_SYNC_PATCH=0/false/no` must read as *enabled* — a plain
  truthiness check on `"0"` silently kept the patch off during one attempt.
- **Root cause found (17 Dec, KD-guard attempt):** rank1's own log contained
  three identical `torch.OutOfMemoryError` traces in the KD aligner
  (`kl_div`, 384 MiB alloc failing with ~370 MiB free) — hidden from the shared
  log by tee buffering in every earlier diagnosis. Rank1 runs ~2 GB hotter on
  VRAM than rank0 at identical config (rect-shape order → fragmentation), so
  it OOM-dies first at epoch tail; the peer then hangs at its next collective.
  **Fix:** wrap the whole KD loss computation (aligner + head/DFL) in
  `try/except torch.cuda.OutOfMemoryError` → free GPU, disable KD, continue on
  GT loss. With batch 16 / chunk 2 this config completed epoch 1 (checkpoint
  saved; master-eval P 0.276 · R 0.245 · mAP50 0.152 · mAP50-95 0.048).
  Two companion bugs found in the same window: (a) Ultralytics TOCTOU race —
  both ranks `results.csv.unlink()` at trainer init when the file pre-exists;
  loser dies at startup (patched to `missing_ok=True` in `cluster_launch.py`);
  (b) guardian probe counted dataloader workers as mains (blind to real deaths)
  and once restarted a healthy rank on a single miscounted probe — probe now
  matches only `python -u worker_launch.py`, and RANK_DEAD requires two
  consecutive dead readings.
- **Resolution (17 Dec, epoch 1 PASSES):** the lagging rank was dying of
  **CUDA OOM inside the KD criterion** (`F.kl_div` in `CWDFeatureAligner.forward`,
  captured traceback on worker2; 3 historical `OutOfMemoryError` traces were
  sitting in worker2's own log all along, hidden by tee buffering in the shared
  log). Memory peaks at epoch tail (fragmentation + dense batches + teacher
  activations), the OOMing rank exits, and its peer hangs at the next collective
  until the watchdog dump — hence the alternating lagging side and identical
  SeqNum. Bisects exonerated KD *presence* (crash persisted with KD off at
  batch 16 because the same unguarded aligner/head loss code paths in
  `DistillationCriterion.__call__`… plus dataloader stalls), spawn/forkserver,
  persistent workers, val workers, and the no_sync patch (counts matched with
  it off). **Fix:** wrap the entire KD loss computation in
  `try/except torch.cuda.OutOfMemoryError` → free GPU, disable KD for the rest
  of the run, continue on GT loss (never kill the rank). Config settled at
  batch 16 / KD chunk 2 / workers 0 / no_sync on / timeout 3600 s.
  Result: first completed student epoch + checkpoint; master-node evaluation
  of epoch 1: P 0.276 · R 0.245 · mAP50 0.152 · mAP50-95 0.048 (early-epoch
  baseline, expected to climb). A post-fix guardian false-positive (single
  miscounted probe → unnecessary rank restart, ERR-13 follow-up) was hardened
  with probe-count parsing fixes and 2-cycle RANK_DEAD debounce.
- **Guardian note:** the guardian was paused during diagnosis; its overnight
  restart loop (41 executions, breaker-bounded) is fully logged in
  `guardian/guardian.log`. It resumes once a config passes epoch 1.
- **Solo fallback (17 Dec):** the val-off DDP attempt still died at the epoch
  transition, and a single-GPU run on worker1 then died silently during
  student-dataloader creation (forkserver orphaned, no traceback, no OOM in
  dmesg/journal) — the same forkserver-spawn context implicated in the DDP
  lags. Relaunched solo with **dataloader workers = 0 everywhere**
  (in-process loading; no forkserver spawn exists in its path), validation
  back ON (safe single-rank). This is the currently-running configuration
  while the DDP transition is diagnosed offline. Note: one DDP "bisect 2"
  verdict was later found confounded — the solo launch overlapped it on
  worker1 — so the no-sync-on config still owes one clean retest.
- **Impact (historical):** student training could not pass epoch 1 until resolved; teacher artifacts
  and the distill set were unaffected and reused across attempts (~15 min overhead
  per attempt: merge + teacher eval; distill/pseudo-labels are reused).
- **Final resolution (21 Dec 2026):** two distinct epoch-tail faults were fixed:
  (1) the KD aligner CUDA OOM (OOM guard, already described), and (2) in the 3-node
  smoke, `BaseTrainer.final_eval()` stripping `last.pt`/`best.pt` in place while
  all ranks read `best.pt` over sshfs (every node has `LOCAL_RANK=0`, so the
  `torch_distributed_zero_first` barrier did not CPU-synchronize the ranks). Fix:
  `cluster_launch._apply_trainer_patches()` installs a DDP-safe `final_eval` that
  atomically strips on rank 0 (`strip_optimizer` to temp + `os.replace`) and
  broadcasts a status object before any follower loads the checkpoint; runtime
  Ultralytics `.py` hashes are checked for parity across all 3 nodes by
  `scripts/preflight_cluster.sh`. Verified: 3-rank smoke trained epoch 1 with
  identical sync reports on all ranks, completed all-rank distributed validation
  and epoch barriers, passed `final_eval` and multi-rank export, and returned
  `ALL_OK` / exit 0 on all ranks. Distributed validation (`CLUSTER_ALL_RANK_VAL=1`)
  and epoch barriers (`CLUSTER_EPOCH_BARRIER=1`) are enabled again. See
  `docs/CHANGES_2026-12-20_cluster_sync.md` §7–§8.

## ERR-11 — Rate fluctuations and ~20 s stalls 🔧

Measured on student epoch 1 (batch 16 global, local copies — the best config so far):

- 200-batch windows swing **63 → 34 → 59 → 58 → 23 → 36 → 41 → 16 img/s**
  (best steady ~63 img/s vs 43 img/s at batch 4; epoch average ~36 img/s).
- **9 stalls of ~19–23 s** (batches 268–270, 885–889 ≈ 61 s freeze, 1181, 1393,
  1419). Stalls occur at low instance counts too (1–10), so they are **not**
  density-driven; they correlate with the RAM-pressure windows (worker2 available
  RAM fell to 604 MiB; swap engaged on both nodes).
- Contributors, in order: (1) **sshfs JPEG reads** (~35 MB/s + latency spikes;
  worker2 GPU sampled at 0% while starved — fixed by local NVMe copies, see
  ERR-14 workaround); (2) **RAM/swap thrash** at validation-adjacent peaks
  (mitigated: workers 6→4, 16 GB swap, `vm.swappiness=10`); (3) KD teacher bursts
  every 2nd batch and dense-batch compute variance (minor, inherent);
  (4) first-epoch page-cache warming.
- A 90 s measurement window once averaged **10.1 img/s** vs 43 img/s steady —
  i.e. long stalls, not low peak throughput, dominate the loss. Epoch-1 elapsed
  10:26 for 1,424 iterations (batch 8/rank) ≈ 36 img/s effective.

## ERR-12 — RAM OOM at epoch-1 validation spawn (batch 16 + disk cache) ✅ mitigated

- **Symptom:** with `STUDENT_BATCH=16` + `.npy` disk cache + 8 workers (rank1),
  worker2's main process was kernel-OOM-killed at the epoch-1 validation spawn
  (`anon-rss: 9.1 GB`, total-vm 88 GB); rank0's forkserver spawn then failed with
  `pickle data was truncated` (peer death mid-spawn) and NCCL tore down.
- **Fix (all applied):** dataloader workers 8 → 6 → **4 per rank**; cache reverted
  `disk → off` (local NVMe reads are fast; the val loader had also written 20 GB of
  `.npy` into the *shared* merged tree — cleaned up); **16 GB swapfile** on both
  workers (persisted in fstab, `vm.swappiness=10`). Post-fix headroom at rest:
  worker1 4.2 GB available, worker2 6.5 GB available.
- **Note:** swapping converts hard OOM-kills into slowdowns (see ERR-11 stalls) —
  it is a safety net, not a substitute for fitting workers to RAM.

## ERR-13 — Guardian false-kill loop (first live test) ✅

- **Sequence:** guardian (v1) relaunched dead ranks correctly, then during the
  relaunched run's **merge phase** (GPU legitimately 0% for ~15 min) it fired
  `GPU_IDLE`/`BATCH_STALL` false positives — the dashboard still showed the previous
  run's frozen epoch/batch. The local model chose `kill_leftovers_w1`, which SIGKILLed
  the healthy starting rank; a second cycle repeated it. Breaker cooldowns then
  alternated block/allow, oscillating for ~20 min.
- **Fixes (all live):** `kill_leftovers_*` **removed from the model-selectable
  allowlist** (executor-internal only, used inside restarts); stage-aware detection
  (idle/stall suppressed unless pipeline stage ∈ {teacher_train, student_train,
  rect_ft, distill}); 20-min post-restart grace suppressing idle/stall;
  **global** 900 s cooldown between *any* two mutating actions; heartbeat verdicts
  can never execute without a concurrent anomaly. Guardian version committed to the
  repo (`guardian/local_ai_guardian.py`).
- **Verified:** subsequent cycles during healthy training/eval are quiet
  (`anomalies=[]`); a genuine GPU-idle blip correctly produced `notify_only`.

## ERR-14 — Bind-mount over sshfs refused by kernel ✅ workaround

- **Attempt:** bind-mount a local NVMe copy of `datasets/distill` over the sshfs
  mountpoint directory for transparent speed (worked on a normal `/mnt` dir,
  failed on the FUSE subdirectory: `bind … failed`, exit 32).
- **Workaround (in use):** per-rank local distill copy at `~/nidar_local/distill`
  with a per-rank local YAML (`worker_launch.py` wraps `build_distill_once`:
  sync-if-stale via label counts, rewrite `path:` to the local copy, val/test paths
  still reference the shared merged set for once-per-epoch validation).
  No root mounts or reboot persistence needed (copy lives on local NVMe).

## ERR-15 — Master laptop network stalls external downloads 🔧

- **Symptoms:** repeated TLS handshake timeouts / DNS i/o timeouts to
  `github.com`, `api.github.com`, and the Ollama registry (R2) — device-code login
  POSTs and the `qwen2.5-coder:7b` pull died mid-flight; one token POST failed with
  `network is unreachable` over IPv6.
- **Cause:** flapping IPv6 route/DNS on the master (the machine's own Cloudflare
  tunnel script already documents IPv6-RA flaps stranding connections).
- **Workarounds used:** temporary `/etc/hosts` IPv4 pins for github hosts (removed
  after auth), `GODEBUG=netdns=cgo` for `gh`. The guardian runs the already-pulled
  `qwen2.5:3b` **fully offline** (no network in its loop except LAN SSH/dashboard);
  upgrading the guardian model to `qwen2.5-coder:7b` remains pending a healthy route.
- **GitHub scope grants** (`delete_repo`, `user`) still pending a successful device
  approval within the ~15 min code window; repo deletions/profile fields are staged
  and ready to apply immediately on approval.

## ERR-16 — Orphaned dataloader workers after crashes 🔧

- **Symptom:** after NCCL aborts, forkserver/spawn dataloader workers survive as
  orphans (seen holding ~600 MiB GPU context and `/dev/shm` semaphores), inflating
  process counts and confusing health checks (`pgrep -c worker_launch` ≥ 5).
- **Safe cleanup pattern (mandatory before every relaunch):** kill by exact bracket
  patterns only, e.g. `pgrep -f '[w]orker_launch'`, `pkill -f 'multiprocessing[.]forkserve[r]'`,
  `pkill -f 'multiprocessing[.]spawn[.]main'` — never bare `pkill -f worker_launch`,
  which also matches the launching shell itself (bit us repeatedly early on).
  Verify `pgrep -c` == 0 and GPU memory back to idle before relaunching.
  Guardian's restart executor performs exactly this sequence internally.

## ERR-17 — `final_eval` checkpoint race + Ultralytics drift across nodes ✅

- **Symptom (3-rank smoke):** ranks 1/2 died in `_do_train -> final_eval`
  loading `best.pt` with `RuntimeError: PytorchStreamReader failed reading zip
  archive: failed finding central directory`; rank 0 then hung in the final
  validator. Logs showed rank 0 stripping `last.pt`/`best.pt` at that moment.
- **Root cause:** stock Ultralytics `final_eval` calls `strip_optimizer` on rank 0
  and then validates `best.pt` on all ranks. On this cluster the checkpoints live
  on rank 0's disk and are read over sshfs; `torch_distributed_zero_first(LOCAL_RANK)`
  cannot order the ranks because all three nodes use `LOCAL_RANK=0`, and an NCCL
  `dist.barrier()` is asynchronous on the GPU stream, so follower CPUs proceeded
  mid-rewrite. Separately, worker2's `models/yolo/detect/train.py` was an older
  copy (231 Ultralytics `.py` files differed between nodes), a known ERR-10-class
  hazard (different collective behaviour per rank).
- **Fix:** `cluster_launch._apply_trainer_patches()` patches `BaseTrainer.final_eval`
  for DDP only: rank 0 strips to `path.stripping.<pid>.tmp` and `os.replace`s it,
  then publishes `[status]` via `dist.broadcast_object_list(src=0)`; followers
  raise on an error status, otherwise all ranks validate the completed checkpoint.
  Non-DDP runs delegate to the original method. All 231 Ultralytics `.py` files
  were synchronized across nodes and the hashes added to the preflight gate.
  `strip_optimizer`'s return value is used to carry `train_results` into `best.pt`.
- **Verified:** 3-rank smoke exit 0 everywhere (`ALL_OK`), with atomic strip
  lines and successful final validation; preflight reports 231/231 identical
  files on all 3 nodes.

## ERR-18 — Dashboard/launcher configuration drift ✅

- **Symptoms:** stale 2-node node list, references to `:8765`, a password in
  `dashboard.env`, and SSH parsing that could not use per-host users (worker2
  must be reached as `arco`).
- **Fix:** `training_dashboard.py` defaults to
  `10.42.0.1:master:jathnielj,10.42.0.2:worker1:jathnielj,10.42.1.50:worker2:arco`,
  uses port 8766 by default with a duplicate-port guard, queries the per-node GPU
  agent `:8767` first and falls back to BatchMode SSH with the per-host user;
  `CLUSTER_NODES` supports `ip[:role][:user]` or `user@ip[:role]`. `dashboard.env`
  contains no password. `cluster_launch.py` and `training_dashboard.py` CLI
  defaults are both 8766. The launch banner is node-count neutral
  (`===== NIDAR CLUSTER LAUNCH … =====`), with the dashboard still accepting
  legacy `TWO-4070`/`SOLO` banners.
- **Verified:** `/api/status` reports all three nodes `ok=true` (one GPU each,
  correct per-host user); `/api/data` reports fresh log age and the current run.

---

## Diagnostic playbook (what actually cracked these)

1. **FlightRecorder:** `TORCH_NCCL_TRACE_BUFFER_SIZE=1048576` — prints the failed
   collective's Python stack on both ranks; decisive for ERR-10.
2. **dmesg / journal with timestamp windows** around the death second (OOM, oomd,
   segfaults) — negative results are evidence too (ERR-01 vs ERR-10 separation).
3. **Dashboard APIs** (`/api/data`, `/api/status`) for progress + pipeline stage +
   cluster GPU in one shot; the 8-stage pipeline tracker exists because epoch lines
   alone mislead during merge/eval/distill phases.
4. **Per-rank own logs are tee-buffered and lag** — forensics belong in the shared
   `output/training.log` (both ranks tee there) plus `/proc/<pid>/environ` sanity
   checks that launch env actually reached the process.
5. **Identical SeqNum across attempts = deterministic logic bug**, not a flaky
   network — chase the asymmetric branch in code, not the cable (though the cable
   had its own EEE/CRC issue, now fixed).
6. **Process-count hygiene:** count mains with the exact
   `pgrep -f '[w]orker_launch.py --yes'` pattern and confirm etime; duplicates and
   orphans invalidated several early "is it alive?" checks.

## Open items (status 21 Dec 2026)

- ✅ **ERR-10 epoch-end desync** resolved (KD OOM guard + DDP-safe `final_eval` +
  package/route parity); all-rank validation and epoch barriers re-enabled and
  verified in the 3-rank smoke. ✅ **ERR-17/18** resolved (shared-checkpoint strip
  race, Ultralytics drift, dashboard/launcher defaults).
- 🔧 **Guardian model upgrade** to `qwen2.5-coder:7b` (pull blocked by ERR-15);
  `qwen2.5:3b` suffices for allowlisted triage meanwhile.
- 🔧 **GitHub account cleanup** (repo deletions + profile fields, ERR-15) and
  pushing the locally committed documentation/scripts: SSH key rejected and no
  `gh` CLI/token, so `git push` is currently blocked.
- 🔧 **Pins** must be set via the web UI — GitHub removed the GraphQL pin mutation
  (`pinRepository` no longer exists on the Mutation type).
- 🔧 **Worker persistence:** no non-interactive sudo on workers, so systemd
  `enable-linger`/system-level units cannot be installed there; the master's
  dashboard (`nidar-master.service`, :8766) and GPU agent
  (`nidar-gpu-agent.service`, :8767) persist as user units, worker agents are
  started manually. Inter-subnet routes must be re-added after a reboot.
