"""Rank-1 (worker node) launcher.

The worker sees this project over sshfs (mounted at the same absolute path as on
the master), so it must NOT rebuild the merged dataset / SAHI patches: that would
delete and rewrite ~40k files on the shared disk while rank 0 is using them.
Instead it reuses the dataset files produced by rank 0 and joins the DDP run.
"""
import multiprocessing as _mp
import os

# spawn start-method is OPT-IN (USE_SPAWN_METHOD=1): the only config proven to
# pass epoch 1 (KD-guard attempt) used the forkserver default. A/B attempts
# with spawn set crashed identically at the epoch transition (ERR-10).
if os.environ.get("USE_SPAWN_METHOD") == "1":
    try:
        _mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

import advance_training as at

# Optional speed knobs (env-driven so both ranks stay in sync):
#   STUDENT_BATCH_OVERRIDE=16      global student batch (8/rank under DDP) @576x1024
#   KD_TEACHER_CHUNK_OVERRIDE=4    teacher micro-batch for online KD forwards
if os.environ.get("STUDENT_BATCH_OVERRIDE"):
    at.STUDENT_BATCH = int(os.environ["STUDENT_BATCH_OVERRIDE"])
    print(f"[worker] STUDENT_BATCH overridden -> {at.STUDENT_BATCH} (global; DDP splits per rank)")
if os.environ.get("KD_TEACHER_CHUNK_OVERRIDE"):
    at.KD_TEACHER_CHUNK = int(os.environ["KD_TEACHER_CHUNK_OVERRIDE"])
    print(f"[worker] KD_TEACHER_CHUNK overridden -> {at.KD_TEACHER_CHUNK}")
if os.environ.get("KD_EVERY_OVERRIDE"):
    # Per-rank KD cadence is SAFE to differ: KD forwards are local compute with
    # no collectives, so counts stay aligned (used to shed load on worker2,
    # the repeat OOM victim - see ERROR_LOG ERR-10).
    at.KD_EVERY_N_BATCHES = int(os.environ["KD_EVERY_OVERRIDE"])
    print(f"[worker] KD_EVERY_N_BATCHES overridden -> {at.KD_EVERY_N_BATCHES}")
if os.environ.get("DISABLE_KD"):
    at.ENABLE_ONLINE_KD = False
    print("[worker] ONLINE KD DISABLED (epoch-end desync bisect)")

# Persistent dataloader workers (ERR-10): with persistent_workers=False the val
# loader workers are forkserver-spawned at the END of epoch 1 (first validate()),
# and that spawn intermittently stalls one rank for 10+ minutes while its peer
# waits in a collective -> watchdog teardown. Persistent workers spawn once at
# setup and are reused every epoch, eliminating the epoch-end spawn entirely.
try:
    import ultralytics.data.build as _udb

    _OrigIDL = _udb.InfiniteDataLoader

    class _PersistentIDL(_OrigIDL):
        def __init__(self, *a, **k):
            if k.get("num_workers", 0) and "persistent_workers" not in k:
                k["persistent_workers"] = True
            super().__init__(*a, **k)

    _udb.InfiniteDataLoader = _PersistentIDL
    print("[worker] InfiniteDataLoader patched: persistent_workers=True")
except Exception as _e:
    print(f"[worker] persistent-workers patch failed: {_e}")

# Validation loader runs IN-PROCESS (workers=0) during training (ERR-10):
# the lagging rank stalls 10+ min in forkserver spawn of val workers at the
# epoch->val transition (first val iteration), under RAM pressure with train
# workers resident. workers=0 eliminates that spawn entirely; val is slower
# per epoch (~1-2 min) but never desyncs. Train loader keeps persistent workers.
try:
    import ultralytics.data.build as _udb2

    _orig_bd = _udb2.build_dataloader

    def _bd_no_val_workers(*a, **k):
        import inspect

        sig = inspect.signature(_orig_bd)
        bound = sig.bind_partial(*a, **k)
        if not bound.arguments.get("shuffle", True):
            bound.arguments["workers"] = 0
        return _orig_bd(*bound.args, **bound.kwargs)

    _udb2.build_dataloader = _bd_no_val_workers
    try:
        import ultralytics.models.yolo.detect.train as _dt

        _dt.build_dataloader = _bd_no_val_workers
    except Exception:
        pass
    try:
        import ultralytics.engine.validator as _ev

        if hasattr(_ev, "build_dataloader"):
            _ev.build_dataloader = _bd_no_val_workers
    except Exception:
        pass
    print("[worker] build_dataloader patched: validation workers=0 (in-process val)")
except Exception as _e:
    print(f"[worker] val-workers patch failed: {_e}")

# Disable per-epoch validation during STUDENT training (ERR-10 workaround):
# every attempt dies at the epoch->val transition. With val off, epochs run
# back-to-back; best/last checkpoints still save, and val mAP is measured
# offline (evaluate_all/quick_val_map paths, which are proven). Re-enable
# once the epoch-end desync root cause is confirmed.
try:
    _orig_bta = at.base_train_args

    def _bta_no_val(*a, **k):
        d = _orig_bta(*a, **k)
        if k.get("is_student"):
            d["val"] = False
        return d

    at.base_train_args = _bta_no_val
    print("[worker] student val disabled per-epoch (ERR-10 workaround; offline eval instead)")
except Exception as _e:
    print(f"[worker] val-off patch failed: {_e}")

# faulthandler: send SIGUSR1 to a hung rank to dump all thread stacks to the log.
try:
    import faulthandler
    import signal

    _fh_rank = os.environ.get("RANK", "x")
    _fh_file = open(f"/tmp/fh_rank{_fh_rank}.log", "a")
    faulthandler.register(signal.SIGUSR1, file=_fh_file)
except Exception:
    pass

# --- Local distill copy (both ranks): train from NVMe, not sshfs -------------------
# The distill set (~6 GB) is rsync'd once to ~/nidar_local/distill on each worker.
# Reading JPEGs over sshfs (~35 MB/s + latency spikes) starves the dataloaders and
# stalls both ranks at DDP sync points; local reads are ~10-50x faster. After the
# shared build/reuse decision, point this rank at its local copy via a local YAML
# (val/test paths in the YAML still reference the shared merged set - one pass/epoch).
# If the shared set was rebuilt (label counts differ), re-sync the local copy first.
def _local_distill_yaml():
    import subprocess
    from pathlib import Path

    import yaml as _yaml

    local_dir = Path.home() / "nidar_local" / "distill"
    shared_dir = at.DATA_DIR / "distill"

    def _count(d):
        lbl = d / "train" / "labels"
        try:
            return sum(1 for p in lbl.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        except OSError:
            return 0

    if not (local_dir / "train" / "images").exists():
        print("[worker] no local distill copy at ~/nidar_local/distill - training from shared sshfs path")
        return None

    def _wrap(teacher, merged_yaml, device):
        shared_yaml = _orig_build_distill_once(teacher, merged_yaml, device)
        if _count(local_dir) != _count(shared_dir):
            print(f"[worker] local distill stale (local={_count(local_dir)} shared={_count(shared_dir)}); rsyncing...")
            subprocess.run(["rsync", "-a", str(shared_dir) + "/", str(local_dir) + "/"], check=False)
        cfg = _yaml.safe_load(Path(shared_yaml).read_text())
        cfg["path"] = str(local_dir.resolve())
        local_yaml = Path.home() / "nidar_local" / "data_distill_local.yaml"
        local_yaml.write_text(_yaml.safe_dump(cfg))
        print(f"[worker] student data from LOCAL copy: {local_dir} ({_count(local_dir)} images)")
        # Keep cache OFF (local NVMe JPEG reads are fast; the .npy disk cache pushed
        # worker RAM over the edge at epoch-1 validation spawn - 14 GB nodes OOM).
        at.DATASET_CACHE = "off"
        return str(local_yaml)

    return _wrap


_orig_build_distill_once = at.build_distill_once
_local_wrap = _local_distill_yaml()
if _local_wrap is not None:
    at.build_distill_once = _local_wrap

if int(os.environ.get("RANK", "0")) != 0:
    def merge_datasets(folders):
        import time

        out_dir = at.DATA_DIR / "merged"
        merged_yaml = out_dir / "data_merged.yaml"
        # Rank 0 rmtree()s and rebuilds datasets/merged at startup, so the yaml may not
        # exist yet (or may vanish mid-rebuild) when rank 1 arrives. The real
        # merge_datasets() writes data_merged.yaml + the per-source yamls only at its
        # very end, so "all yamls present and mtime-stable" = rank 0's merge is done.
        deadline = time.time() + 3600
        last_mtime, stable_since = None, None
        while time.time() < deadline:
            ok = merged_yaml.exists() and all(
                (out_dir / f"data_test_{tag}.yaml").exists() for tag in folders
            )
            if ok:
                mtime = merged_yaml.stat().st_mtime
                if mtime == last_mtime:
                    if stable_since is not None and time.time() - stable_since >= 15:
                        break
                else:
                    last_mtime, stable_since = mtime, time.time()
            else:
                last_mtime, stable_since = None, None
            time.sleep(5)
        else:
            raise RuntimeError(f"[worker] timed out waiting for rank 0 to finish the merged dataset ({merged_yaml})")
        has_test = (out_dir / "test" / "images").exists()
        per_source = []
        for tag in folders:
            y = out_dir / f"data_test_{tag}.yaml"
            if y.exists():
                per_source.append((tag, str(y)))
        print("[worker] reusing merged dataset from master (no rebuild on rank 1)")
        return str(merged_yaml), has_test, per_source

    at.merge_datasets = merge_datasets

    # Disk streaming on the worker: originals over sshfs + OS page cache. Avoids RAM cache
    # (decoded dataset >> worker RAM) and avoids both ranks writing the same .npy disk-cache
    # files over the network (race + ~54 GB over GigE). Master uses the .npy disk cache locally.
    at.DATASET_CACHE = "off"
    print("[worker] cache mode: disk streaming (cache=False)")

    # RTX 4070 node: 0 student workers (in-process loading). Every worker-based
    # configuration (forkserver/spawn, 0-8 workers, persistent or not) stalls
    # one rank >600s in the epoch tail dataloader (ERR-10). workers=0 removes
    # the entire worker-death/starvation class; decode cost is overlapped by
    # prefetch=0 simplicity and local NVMe reads at batch 16/rank.
    at.TEACHER_WORKERS = 8
    at.STUDENT_WORKERS = 0

if int(os.environ.get("RANK", "0")) == 0:
    at.STUDENT_WORKERS = 0

import cluster_launch

if __name__ == "__main__":
    cluster_launch.main()
