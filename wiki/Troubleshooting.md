# Troubleshooting

Condensed from `docs/ERROR_LOG.md` (ERR-01…18, 15–21 Dec 2026) and
`docs/DEBUG_APPEND_LOG.md`. Status key: ✅ fixed · 🔧 fixed/monitoring · 🟠 open.

## Error summary

| ID | Symptom | Root cause | Status |
|---|---|---|---|
| ERR-01 | Kernel OOM-kills rank during validation | Ultralytics doubles val workers on top of resident train workers; 14 GB RAM exceeded | ✅ patched val workers |
| ERR-02 | Rank 0 hangs ~3 h after worker reboot | Peer death → NCCL watchdog (10800 s) | 🔧 guardian detection |
| ERR-03 | Dashboard shows worker2 blank | NM shared-mode FORWARD REJECT + GPU agent down | ✅ |
| ERR-04 | `nvidia-smi` NVML mismatch | Userspace/kernel driver mismatch after apt upgrade, no reboot | ✅ reboot |
| ERR-05 | Pseudo-label build races | Both ranks rebuild shared `distill` tree | ✅ rank-0-only + marker |
| ERR-06 | Second `train()` impossible | `init_process_group` twice | ✅ PG reuse patch |
| ERR-07 | Standalone `model.val()` crashes | `dist.get_world_size()` on uninitialised group | ✅ safe_val |
| ERR-08 | Rank1 `FileNotFoundError: data_merged.yaml` | Rank0 `rmtree`s while rank1 arrives | ✅ token handshake |
| ERR-09 | KD callback `DDP has no attribute model` | Callback assumes unwrapped model | ✅ `_unwrap_ddp` |
| ERR-10 | Epoch-end collective desync (ALLREDUCE vs BROADCAST mismatch) | KD-aligner CUDA OOM at epoch tail → ranks diverge; later: dataset copies diverged by file *names*; later: `final_eval` strip race | ✅ KD OOM guard + `rsync --delete` mirroring + atomic strip/broadcast; 3-rank smoke verified |
| ERR-11 | Rate fluctuations, ~20 s stalls | sshfs JPEG reads, RAM/swap thrash | 🔧 local copies |
| ERR-12 | RAM OOM at epoch-1 validation spawn | 8+8 workers + disk cache on 14 GB node | ✅ mitigated (workers 0 / cache off) |
| ERR-13 | Guardian kills healthy starting run | GPU-idle rules fire during merge phase | ✅ stage-aware suppression |
| ERR-14 | Bind-mount over sshfs fails | Kernel refuses bind onto FUSE subdir | ✅ per-rank local YAML |
| ERR-15 | GitHub/Roboflow downloads die | Flapping IPv6 route + DNS timeouts on master | 🔧 |
| ERR-16 | Orphan dataloader workers survive crashes | SIGKILLed mains leave spawn/forkserver workers holding GPU contexts | 🔧 kill by pattern before relaunch |
| ERR-17 | `final_eval` checkpoint race + package drift | Rank0 strips `last.pt` in place over sshfs while followers load; venvs diverged | ✅ atomic replace + preflight parity |
| ERR-18 | Dashboard/launcher config drift | Stale 2-node defaults, `:8765`, password in env | ✅ unified `cluster.env`, port 8766 |

## The epoch-tail desync (ERR-10) — three stacked causes

1. **KD aligner CUDA OOM** at the epoch tail (worker2 log: 384 MiB alloc with
   ~370 MiB free, hidden by tee buffering). The lagging rank skipped
   collectives → sequence divergence. Fix: OOM-guard the whole KD loss;
   continue on GT loss.
2. **Dataset divergence**: local distill copies synced with `rsync -a`
   (no `--delete`) accumulated stale files — counts looked equal (27,046 vs
   27,046) but **names differed**, so ranks ran different batch counts
   (canonical set is 22,770). Fix: always `rsync -a --delete`, verify by
   name-manifest hash; per-epoch `[sync]` reports + abort on mismatch.
3. **`final_eval` strip race**: stock Ultralytics strips optimizer state from
   `last.pt`/`best.pt` in place; on shared sshfs followers opened a
   half-written zip. Fix: atomic temp-file + `os.replace()` on rank 0,
   status broadcast before followers load.

## Currently open / watch

- **Sync-report anomaly (21 Dec, current log segment):** ranks agree on
  dataset/batches but optimizer steps differ (12,418 vs 12,038) →
  `WARNING ranks DISAGREE - epoch-tail deadlock risk`. Investigate before
  trusting long DDP runs; solo fallback is the proven path.
- **Inter-subnet routes are not persistent across reboot** on workers
  (`ip route add … via …` needed after restart, or make persistent in NM).
- **Solo OOM ladder:** batch 32 → alloc failures; batch 16 → 32 warnings +
  KD guard fired; batch 8 settled it. GPU ceiling is close at 576×1024 rect.
- **Solo distill race (19 Dec log):** `FileNotFoundError` in `copy2` during
  distill build when the source tree changed mid-copy — rebuild markers
  (`clean build`, check label counts) before relaunching solo.
- **NCCL watchdog 3600 s** means a stuck rank costs up to an hour; consider a
  shorter timeout + the bundled faulthandler capture (`SIGUSR1` →
  `/tmp/fh_rank*.log`).

## First checks when a run misbehaves

```bash
bash scripts/preflight_cluster.sh        # parity + reachability first
nvidia-smi                               # NVML/driver sanity (ERR-04)
# dashboard :8766 — check "Log updated Xs ago · STALE" and [sync] verdicts
grep -E "\[sync\]|OutOfMemory|NCCL" ~/single_train.log | tail -n 50
ls ~/nidar_local/distill/train/images | wc -l   # must equal shared count AND names
ssh <worker> 'ls ~/nidar_local/distill/train/images | wc -l'
# orphan workers holding GPU contexts (ERR-16):
nvidia-smi | grep -A2 Processes
```

## Known non-issues

- ~340 `runs/detect/val-*` folders are repeated-evaluation output, not ranked
  results — prune freely.
- Epoch-1 `nan` val losses in teacher-v2 `results.csv` are a resume artefact.
- Code-version drift: local tree (21 Dec) is ahead of GitHub `main` (19 Dec);
  if wiki/code disagree with GitHub, the local tree wins — sync pending.
