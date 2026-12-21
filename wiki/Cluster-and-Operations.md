# Cluster and Operations

## Topology evolution

The GitHub README/code (≤19 Dec 2026) describes a **2-node** RTX 4070 setup.
The local Dec 20–21 tree and `~/nidar_master_cfg/cluster.env` define the
current **3-node** job: master (rank 0) + worker1 (rank 1) + worker2 (rank 2),
one RTX 4070 12 GB per node, NCCL over a dedicated GbE interconnect
(TCPStore rendezvous on `MASTER_ADDR:MASTER_PORT`, default port 29500 in
`cluster.env` — values are site-specific; see the file on the master).

Hosts involved in this wiki's examination (21 Dec 2026):

| Host | GPU | Role in snapshot |
|---|---|---|
| `nm-ubuntu` | RTX 4070 12 GB | Rank-0-class node: `worker_launch.py --yes --trust-teacher` live since 13:15, dashboard `:8766` |
| `jaths-linux` | RTX 5050 8 GB | GitHub **publish host only** (its `nidar-person-training` clone @ `c2c5697` / GitHub `main` are **stale**, 19 Dec — not a source of truth), `gh` authenticated as `jathniel-07`; used to publish this wiki. Also has `gpu_agent.py` launcher (`nidar_agent.sh`, :8767) |
| worker nodes (2 more) | RTX 4070 12 GB each | DDP ranks 1/2 in the documented 3-node config |

## Two filesystem rules (learned the hard way)

1. **Same-path rule.** Workers mount the master's project over sshfs at the
   *identical absolute path* (locally: `~/Documents/NIDAR/Model Training`
   is a symlink → `~/nidar_project`). Code derives paths from `__file__`, so
   identical mounts make relaunches work everywhere with one copy of
   datasets/checkpoints.
2. **Local-copy rule.** Each node trains from a local NVMe copy of the
   distill dataset (`~/nidar_local/distill`) via a per-rank local YAML.
   sshfs JPEG reads (~35 MB/s + latency) starved dataloaders. Copies are
   mirrored with `rsync -a --delete` and **verified by name-manifest**, not
   just counts (see ERR-10 dataset-divergence root cause).

## Canonical config (`~/nidar_master_cfg/cluster.env`, summarised)

Site IPs/users omitted here — read the file on the master. Knobs in effect:

- `WORLD_SIZE=3`, `MASTER_PORT=29500`
- Student global batch 16 over 3 ranks @576×1024, KD chunk 1; teacher global
  batch 4 @1280 px, KD every 4th batch (overridable per launch)
- `CLUSTER_ALL_RANK_VAL=1`, `CLUSTER_EPOCH_BARRIER=1`,
  `CLUSTER_DISABLE_NO_SYNC_PATCH=0`, `DATASET_CACHE=off`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `NCCL_TIMEOUT_S=3600`,
  `NCCL_DEBUG=WARN`

Per-rank launchers (`nidar_launch_rank0.sh` etc.) source this file, set
`RANK`/`LOCAL_RANK`/socket interface, then run `worker_launch.py`.
`nidar_launch_cluster.sh` starts rank 0 first, sleeps, then SSH-launches the
workers, and writes the launch banner the dashboard slices on.

## Hardware benchmarks (2026-12-19, `nidar_master_cfg/benchmarks.md`)

All three training nodes are equivalent (28 CPU threads, 15 GB RAM,
RTX 4070 ≈ 20 TFLOPS fp32 / ≈61 TFLOPS fp16-bf16, ≈430 GB/s GPU copy), so any
node can host rank 0 and AMP stays on. The shared bottleneck is the network:
paths through worker1 are ~1 GbE-bound (every other path is faster, one link
measures ~2.5 GbE), which is why the `no_sync` gradient patch and KD cadence
matter. System RAM (14 GB usable/worker) — not VRAM — is the tightest
resource (see ERR-01/ERR-12).

## Dashboard, guardian, agents

- **Dashboard** (`training_dashboard.py`, :8766): pipeline-stage cards sliced
  per launch, live activity parsing `[sync]` rank lines, GPU history, log
  freshness/staleness (>120 s = STALE), stale-run protection (a `results.csv`
  >10 min older than the log is never shown as live). GPU stats via agent
  first, key-auth SSH fallback.
- **GPU agent** (`gpu_agent.py`, :8767): per-node `nvidia-smi` JSON.
- **Guardian** (`guardian/local_ai_guardian.py`): LLM supervisor; probes only
  real mains (`python -u worker_launch.py`), 2-cycle debounce, global
  mutation cooldown. **Master validator**
  (`guardian/master_validator.py`) runs offline per-epoch student eval.
  Guardian is currently **OFF by user instruction** (per Dec-18 append log);
  validator + dashboard remain live.
- **Cloudflare proxy** (`cloudflare_proxy.py` + tunnel watchdog): optional
  password-protected publishing of the dashboard. No password in env files
  (ERR-18 cleanup); `dashboard.env` holds non-secret settings only.

## Preflight & parity

`scripts/preflight_cluster.sh` normalises local wheel paths by sha256,
compares all 231 Ultralytics `.py` hashes across nodes, imports
`ncnn`/`pnnx`/`onnxruntime` everywhere, checks driver parity and
worker-to-worker reachability. Dec-21 result: `ALL CHECKS PASSED`.
Package drift between nodes was a real failure class (ERR-17) — never skip
preflight after touching any venv.

## Access note

Nodes are reached over Tailscale SSH / LAN SSH with key auth for automation
(`BatchMode=yes` in launch scripts). Credentials are never stored in this
wiki or the repo.
