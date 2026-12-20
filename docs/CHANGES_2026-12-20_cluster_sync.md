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
- **Stale-run protection.** A `results.csv` run whose marker is more than
  10 minutes older than the training log is no longer treated as the live run
  (previously the newest CSV was the Dec 16 teacher run, so the GUI showed its
  completed epochs).
- **Log freshness.** `/api/data` and `/api/status` expose log mtime, age and a
  `stale` flag (>120 s); the UI shows `Log updated Xs ago · STALE`.
- **Rank-sync reporting** in Live Activity: `[sync]` lines are parsed for equal
  dataset sizes, mismatches, barrier waits and completed validation.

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
