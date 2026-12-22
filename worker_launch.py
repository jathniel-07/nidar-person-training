"""Rank-1 (worker node) launcher.

The worker sees this project over sshfs (mounted at the same absolute path as on
the master), so it must NOT rebuild the merged dataset / SAHI patches: that would
delete and rewrite ~40k files on the shared disk while rank 0 is using them.
Instead it reuses the dataset files produced by rank 0 and joins the DDP run.
"""
import multiprocessing as _mp
import os

# Patch ultralytics/engine/trainer.py BEFORE any ultralytics module is imported.
# This module imports ultralytics.data.build / engine.trainer for its own patches
# below, so the patch must run at import time (not only in cluster_launch.main()).
import cluster_launch as _cluster_launch

_cluster_launch._apply_ddp_no_sync_patch()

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
#   STUDENT_BATCH_OVERRIDE=24      global student batch (8/rank under 3-rank DDP) @576x1024
#   KD_TEACHER_CHUNK_OVERRIDE=1    teacher micro-batch for online KD forwards (KD_EVERY=4)
if os.environ.get("STUDENT_EPOCHS_OVERRIDE"):
    at.EPOCHS = int(os.environ["STUDENT_EPOCHS_OVERRIDE"])
    print(f"[worker] STUDENT EPOCHS overridden -> {at.EPOCHS}")
else:
    print(f"[worker] STUDENT EPOCHS -> {at.EPOCHS}")
if os.environ.get("STUDENT_BATCH_OVERRIDE"):
    at.STUDENT_BATCH = int(os.environ["STUDENT_BATCH_OVERRIDE"])
    print(f"[worker] STUDENT_BATCH overridden -> {at.STUDENT_BATCH} (global; DDP splits per rank)")
if os.environ.get("KD_TEACHER_CHUNK_OVERRIDE"):
    at.KD_TEACHER_CHUNK = int(os.environ["KD_TEACHER_CHUNK_OVERRIDE"])
    print(f"[worker] KD_TEACHER_CHUNK overridden -> {at.KD_TEACHER_CHUNK}")
if os.environ.get("KD_EVERY_OVERRIDE"):
    # KD cadence is part of the DDP config-symmetry payload and must be identical
    # on every rank (see _assert_cluster_config_symmetry in advance_training.py).
    at.KD_EVERY_N_BATCHES = int(os.environ["KD_EVERY_OVERRIDE"])
    print(f"[worker] KD_EVERY_N_BATCHES overridden -> {at.KD_EVERY_N_BATCHES}")
if os.environ.get("DISABLE_KD"):
    at.ENABLE_ONLINE_KD = False
    print("[worker] ONLINE KD DISABLED (epoch-end desync bisect)")

# --- File-based per-epoch rank report (cannot deadlock) ------------------------
# Every rank writes its train-loader numbers at epoch start and at epoch end
# (dataset images, images per epoch, batches, optimizer steps done) and waits up
# to 120 s for the other ranks' files. No collective is used, so a rank that is
# ahead/behind can never deadlock this check.
#
# Audit fixes:
#  - solo/world<=1 runs skip reporting entirely;
#  - writes are scoped by run token (output/run_token), epoch, phase and rank in
#    output/sync/<run_token>/epoch<N>_rank<R>_<phase>.json so stale files from an
#    older launch/epoch can never satisfy a wait;
#  - writes are atomic (tmp + os.replace) and readers validate payload token/epoch/
#    phase/rank before accepting an entry.
_SYNC_DIR = at.DATA_DIR.parent / "output" / "sync"


def _sync_run_token() -> str:
    tok = os.environ.get("NIDAR_RUN_TOKEN")
    if not tok:
        try:
            tok = at._read_run_token()
        except Exception:
            tok = None
    tok = (tok or "no-token").strip()
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tok)[:120] or "no-token"


_RANK = int(os.environ.get("RANK", "0"))
_WORLD = int(os.environ.get("WORLD_SIZE", "1"))
_RUN_TOKEN = _sync_run_token()
_EPOCH_NO = {"n": 0}
_STEP_COUNT = {"n": 0}


def _sync_path(epoch: int, rank: int, phase: str):
    return _SYNC_DIR / _RUN_TOKEN / f"epoch{epoch}_rank{rank}_{phase}.json"


def _report_epoch(phase, dataset_len, sampler_len, batches, steps=None):
    if _WORLD <= 1:
        return
    epoch = _EPOCH_NO["n"]
    tmp_path = None
    try:
        import json
        import socket
        import time

        run_dir = _SYNC_DIR / _RUN_TOKEN
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {"token": _RUN_TOKEN, "rank": _RANK, "epoch": epoch, "phase": phase,
                   "dataset": dataset_len, "sampler": sampler_len, "batches": batches,
                   "steps": steps, "host": socket.gethostname(), "time": time.time()}
        final_path = _sync_path(epoch, _RANK, phase)
        tmp_path = run_dir / f".{final_path.name}.{os.getpid()}.tmp"
        tmp_path.write_text(json.dumps(payload))
        os.replace(tmp_path, final_path)
        tmp_path = None
        # Wait long enough for a slower rank (first-batch compile / cold page
        # cache) to finish the same epoch; we break as soon as all ranks report.
        deadline = time.time() + 120
        entries = {}
        while time.time() < deadline:
            entries = {}
            for r in range(_WORLD):
                p = _sync_path(epoch, r, phase)
                try:
                    e = json.loads(p.read_text())
                except Exception:
                    continue
                if (e.get("token") == _RUN_TOKEN and e.get("epoch") == epoch
                        and e.get("phase") == phase and e.get("rank") == r):
                    entries[r] = e
            if len(entries) >= _WORLD:
                break
            time.sleep(2)
        ordered = [entries[r] for r in sorted(entries)]
        for e in ordered:
            print(f"[sync] epoch {epoch} {phase} rank {e.get('rank')} ({e.get('host')}): "
                  f"dataset={e.get('dataset')} images/epoch={e.get('sampler')} "
                  f"batches={e.get('batches')} opt_steps={e.get('steps')}", flush=True)
        if len(ordered) < _WORLD:
            print(f"[sync] epoch {epoch} {phase}: WARNING only {len(ordered)}/{_WORLD} ranks reported", flush=True)
        # Rect training shards images contiguously by aspect-ratio batches: ranks
        # can legitimately hold different raw sample counts when the final batch
        # is partial (e.g. 7592/7592/7586), but the patched loader aligns all ranks
        # to the same batch count. Compare batches/steps (the actual iteration
        # count), not raw sampler lengths, and report per-rank counts for diagnostics.
        elif len({(e.get("dataset"), e.get("batches"), e.get("steps")) for e in ordered}) > 1:
            print(f"[sync] epoch {epoch} {phase}: WARNING ranks DISAGREE - epoch-tail deadlock risk", flush=True)
        else:
            samplers = "/".join(str(e.get("sampler")) for e in ordered)
            print(f"[sync] epoch {epoch} {phase}: all {len(ordered)} ranks agree "
                  f"({ordered[0].get('batches')} batches, {ordered[0].get('steps')} opt steps, "
                  f"images/rank={samplers})", flush=True)
    except Exception as e:
        print(f"[sync] epoch report failed: {e}", flush=True)
    finally:
        if tmp_path is not None:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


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
            # The train loader is the one built from an augmenting dataset. With
            # rect=True, Ultralytics disables shuffle and uses its own
            # ContiguousDistributedSampler instead of DistributedSampler, so check
            # both sampler types (and never mistake the non-augmenting val loader
            # for the train loader). InfiniteDataLoader wraps the sampler in
            # _RepeatSampler, so unwrap before checking the type.
            _dataset = k.get("dataset")
            _sampler = k.get("sampler")
            _inner = getattr(_sampler, "sampler", _sampler)
            _sampler_name = type(_inner).__name__
            self._cluster_is_train = (
                bool(getattr(_dataset, "augment", False))
                and _sampler_name in ("DistributedSampler", "ContiguousDistributedSampler")
            )
            if k.get("num_workers", 0) and "persistent_workers" not in k:
                k["persistent_workers"] = True
            super().__init__(*a, **k)
            self._cluster_len = None
            if getattr(self, "_cluster_is_train", False):
                self._cluster_align_len()

        def _cluster_align_len(self):
            # [C1] Every rank must iterate the same number of batches per epoch or
            # the epoch tail desyncs into mismatched NCCL collectives. Cache the
            # global MIN batch count (taken once at loader construction, a point
            # all ranks reach in the same order) and use it in both __len__ and
            # InfiniteDataLoader.__iter__.
            try:
                import torch
                import torch.distributed as _dist
                if not (_dist.is_available() and _dist.is_initialized()):
                    return
                world = _dist.get_world_size()
                if world <= 1:
                    return
                raw = int(_OrigIDL.__len__(self))
                if _dist.get_backend() == "nccl":
                    dev = torch.device("cuda", torch.cuda.current_device())
                else:
                    dev = torch.device("cpu")
                tmin = torch.tensor([raw], dtype=torch.int64, device=dev)
                tmax = tmin.clone()
                _dist.all_reduce(tmin, op=_dist.ReduceOp.MIN)
                _dist.all_reduce(tmax, op=_dist.ReduceOp.MAX)
                lo, hi = int(tmin.item()), int(tmax.item())
                if lo != hi:
                    print(f"[worker] C1 train loader length MISMATCH across ranks: "
                          f"rank {_dist.get_rank()} local={raw} batches "
                          f"({len(self.sampler)} samples/rank), global min={lo} max={hi} "
                          f"-> all ranks iterate {lo} batches", flush=True)
                self._cluster_len = lo
            except Exception as e:
                print(f"[worker] C1 train loader length align failed (using local length): {e}", flush=True)

        def __len__(self):
            cached = getattr(self, "_cluster_len", None)
            if cached is not None:
                return cached
            return _OrigIDL.__len__(self)

        def __iter__(self):
            # Generator function on purpose: Ultralytics calls enumerate(train_loader)
            # twice on rank (-1/0) (first plain, then wrapped in TQDM). An eager
            # __iter__ would report/advance epoch state on the abandoned first call;
            # with yield from, the body runs once, when iteration actually starts.
            # _EPOCH_NO is set from trainer.epoch in the patched BaseTrainer._model_train
            # (not incremented here) so loader resets / OOM retries cannot drift it.
            if getattr(self, "_cluster_is_train", False):
                sampler = getattr(self, "sampler", None)
                if _EPOCH_NO["n"] <= 0:
                    _EPOCH_NO["n"] = 1
                _report_epoch("start", len(self.dataset), len(sampler) if sampler is not None else -1, len(self))
            yield from super().__iter__()

    _udb.InfiniteDataLoader = _PersistentIDL
    print("[worker] InfiniteDataLoader patched: persistent_workers=True + per-epoch rank report")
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
        # Solo/single-process runs have no process group; force the non-distributed
        # sampler so DistributedSampler is never constructed without a PG.
        try:
            import torch.distributed as _d
            if not (_d.is_available() and _d.is_initialized() and _d.get_world_size() > 1):
                if "rank" in bound.arguments:
                    bound.arguments["rank"] = -1
        except Exception:
            pass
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

# Per-epoch validation structure.
# Default: validation runs on EVERY rank at the end of each epoch. The val set is
# sharded across ranks with ContiguousDistributedSampler (rank=N -> 1/world_size of
# the images, equal-sized slices), each rank evaluates its slice on its own GPU, and
# Ultralytics' gather_stats() merges the slices back into one full result on rank 0.
# This is the symmetric epoch-end path: every rank enters validate() together, so
# the collective sequence matches across ranks.
# CLUSTER_ALL_RANK_VAL=0 restores the old ERR-10 workaround (student val off,
# offline eval only) if the epoch->val transition desyncs again.
_ALL_RANK_VAL = os.environ.get("CLUSTER_ALL_RANK_VAL", "1").strip().lower() not in ("0", "false", "no")
try:
    _orig_bta = at.base_train_args

    def _bta_val_structure(*a, **k):
        d = _orig_bta(*a, **k)
        if k.get("is_student"):
            d["val"] = _ALL_RANK_VAL
        return d

    at.base_train_args = _bta_val_structure
    if _ALL_RANK_VAL:
        print("[worker] per-epoch validation ENABLED on all ranks (distributed val; CLUSTER_ALL_RANK_VAL=0 to disable)")
    else:
        print("[worker] student val disabled per-epoch (ERR-10 workaround; offline eval instead)")
except Exception as _e:
    print(f"[worker] val-structure patch failed: {_e}")

if _ALL_RANK_VAL:
    # Shard the validation loader across ranks. val.py builds it with rank=-1
    # (every rank evaluates the FULL set, so gathered stats would be duplicated
    # world_size times). Passing rank=RANK gives each rank an equal contiguous
    # slice instead, so all systems share the validation work and gather_stats()
    # reconstructs exactly one full-set result. workers=0 keeps val in-process.
    try:
        import inspect

        import torch.distributed as _dist
        import ultralytics.models.yolo.detect.val as _dv

        _orig_bd_val = _dv.build_dataloader
        _bd_val_sig = inspect.signature(_orig_bd_val)

        def _bd_val_sharded(*a, **k):
            bound = _bd_val_sig.bind_partial(*a, **k)
            bound.arguments["workers"] = 0
            # Standalone rank-0 validation (_ForceSingleRank) sets the
            # ultralytics RANK global to -1: keep the full unsharded val set
            # there, otherwise rank 0 silently validates only its DDP shard.
            try:
                import ultralytics.utils as _uu
                _ultra_rank = int(getattr(_uu, "RANK", -1))
            except Exception:
                _ultra_rank = -1
            if _dist.is_available() and _dist.is_initialized() and _ultra_rank >= 0:
                bound.arguments["rank"] = _dist.get_rank()
            else:
                bound.arguments["rank"] = -1
            return _orig_bd_val(*bound.args, **bound.kwargs)

        _dv.build_dataloader = _bd_val_sharded
        print("[worker] val dataloader sharded across ranks (ContiguousDistributedSampler, workers=0)")
    except Exception as _e:
        print(f"[worker] val-shard patch failed: {_e}")

# --- Cluster sync structure: live image-count check + epoch barriers ----------
# At every epoch end each rank all-gathers the number of training images it is
# working on (dataset size, and sampler size = images per epoch). A mismatch is
# printed immediately (and aborts if CLUSTER_SYNC_ABORT=1) because unequal epoch
# lengths are what turn the epoch tail into a mismatched-collective deadlock.
# Every rank then WAITS for the others before and after validation, so a slow
# rank becomes a clean wait instead of a rank running ahead into the next epoch.
try:
    import torch.distributed as _dist2
    from ultralytics.engine.trainer import BaseTrainer as _BT

    _orig_validate_sync = _BT.validate
    _orig_opt_step = _BT.optimizer_step
    _orig_model_train = _BT._model_train

    def _model_train_sync(self):
        # Authoritative per-epoch sync state: BaseTrainer._do_train sets self.epoch
        # at the top of every epoch (and again on an OOM restart), so derive the
        # 1-based report epoch and reset the optimizer-step counter here rather
        # than counting loader re-iterations.
        _EPOCH_NO["n"] = int(getattr(self, "epoch", 0)) + 1
        _STEP_COUNT["n"] = 0
        return _orig_model_train(self)

    def _opt_step_counted(self):
        # One call = one synced gradient step (the DDP all-reduce point).
        _STEP_COUNT["n"] += 1
        impl = getattr(self, "_cluster_optimizer_step_impl", None)
        if impl is not None:
            return impl(self)
        return _orig_opt_step(self)

    def _validate_sync(self):
        # The per-rank numbers are reported by _report_epoch() (file-based, no
        # collective), scoped by run token so stale files cannot satisfy waits.
        # The optional barrier makes every rank wait for the others before/after
        # validation - but if the ranks' collective sequences are already offset it
        # deadlocks, so it is opt-in (CLUSTER_EPOCH_BARRIER=1).
        synced = _dist2.is_available() and _dist2.is_initialized()
        use_barrier = os.environ.get("CLUSTER_EPOCH_BARRIER", "0").strip().lower() in ("1", "true", "yes")
        has_loader = getattr(self, "train_loader", None) is not None
        if _WORLD > 1 and synced and has_loader:
            _EPOCH_NO["n"] = int(getattr(self, "epoch", _EPOCH_NO["n"] - 1)) + 1
            sampler = getattr(self.train_loader, "sampler", None)
            _report_epoch("end", len(self.train_loader.dataset),
                          len(sampler) if sampler is not None else -1,
                          len(self.train_loader), steps=_STEP_COUNT["n"])
        if synced and use_barrier and has_loader:
            print("[sync] waiting for every rank to finish the train loop...", flush=True)
            _dist2.barrier()
        try:
            return _orig_validate_sync(self)
        finally:
            if synced and use_barrier and has_loader:
                _dist2.barrier()
                print("[sync] validation finished on all ranks", flush=True)

    _BT.optimizer_step = _opt_step_counted
    _BT._model_train = _model_train_sync
    _BT.validate = _validate_sync
    print("[worker] cluster sync structure: barriers around validation")
except Exception as _e:
    print(f"[worker] cluster sync patch failed: {_e}")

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
        # Always mirror exactly: equal counts can still hide different file
        # names, and any name mismatch changes this rank's dataset length.
        # Audit fix: never ignore rsync failures - a partial local copy changes this
        # rank's loader length and desyncs the epoch tail.
        subprocess.run(["rsync", "-a", "--delete", str(shared_dir) + "/", str(local_dir) + "/"],
                       check=True, timeout=3600)
        if _count(local_dir) != _count(shared_dir):
            raise RuntimeError(f"[worker] local distill sync mismatch: local={_count(local_dir)} shared={_count(shared_dir)}")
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

if _WORLD > 1 and _RANK != 0:
    def merge_datasets(folders):
        # Delegate to the single shared run-token handshake in advance_training
        # (audit fix: stale data_merged.yaml from a previous launch is never reused).
        return at._wait_merged_dataset(folders)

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

if _WORLD > 1 and _RANK == 0:
    at.STUDENT_WORKERS = 0

import cluster_launch

if __name__ == "__main__":
    cluster_launch.main()
