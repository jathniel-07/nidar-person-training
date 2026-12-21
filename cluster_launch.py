"""Cluster launcher wrapper around advance_training.py (3-node GPU cluster).

For rank 0 (master): RANK=0 WORLD_SIZE=3 LOCAL_RANK=0 MASTER_ADDR=<rank0-ip> MASTER_PORT=<port>
For ranks 1/2:      RANK=1|2 WORLD_SIZE=3 LOCAL_RANK=0 MASTER_ADDR=<rank0-ip> MASTER_PORT=<port>

Forces the Ultralytics BaseTrainer into cross-process DDP (world_size=3) so gradients are
aggregated across the three GPUs over NCCL (TCPStore rendezvous on MASTER_ADDR:MASTER_PORT).

Also starts a lightweight local web dashboard for observing training metrics (rank 0 only).
"""

import os
import re
import threading


_PATCH_DONE = False


def _apply_ddp_no_sync_patch() -> None:
    global _PATCH_DONE
    # Idempotent: worker_launch calls this at import time (before ultralytics is
    # imported); cluster_launch.main() and spawned DataLoader children inherit
    # the env marker and skip the second call.
    if _PATCH_DONE or os.environ.get("_NIDAR_TRAINER_PATCH_DONE") == "1":
        _PATCH_DONE = True
        return
    _PATCH_DONE = True
    os.environ["_NIDAR_TRAINER_PATCH_DONE"] = "1"
    _disabled = os.environ.get("CLUSTER_DISABLE_NO_SYNC_PATCH", "").strip().lower() not in ("", "0", "false", "no")
    try:
        from importlib.machinery import PathFinder

        spec = PathFinder.find_spec("ultralytics", None)
        if spec is None or not spec.submodule_search_locations:
            print("[Patch] ultralytics package not found, skipping no_sync patch")
            return
        trainer_py = None
        for loc in spec.submodule_search_locations:
            cand = os.path.join(loc, "engine", "trainer.py")
            if os.path.exists(cand):
                trainer_py = cand
                break
        if trainer_py is None:
            print("[Patch] ultralytics engine/trainer.py not found, skipping no_sync patch")
            return
        src = open(trainer_py, encoding="utf-8").read()
        if _disabled:
            # The env var only skips APPLYING the patch - an earlier launch may have
            # already written it into trainer.py. Restore the pristine backup so
            # CLUSTER_DISABLE_NO_SYNC_PATCH=1 really means "no conditional all-reduce".
            # The other two patches below are still applied.
            backup = trainer_py + ".bak-cluster"
            if "_cluster_no_sync_patch" in src and os.path.exists(backup):
                open(trainer_py, "w", encoding="utf-8").write(open(backup, encoding="utf-8").read())
                src = open(trainer_py, encoding="utf-8").read()
                print(f"[Patch] no_sync patch DISABLED via CLUSTER_DISABLE_NO_SYNC_PATCH - "
                      f"restored pristine trainer.py from {backup}")
            else:
                print("[Patch] no_sync patch DISABLED via CLUSTER_DISABLE_NO_SYNC_PATCH (epoch-end desync bisect)")
        changed = False
        if not _disabled and "_cluster_no_sync_patch" not in src:
            pattern = re.compile(r"^([ ]*)self\.scaler\.scale\(self\.loss\)\.backward\(\)[ ]*$", re.M)
            matches = list(pattern.finditer(src))
            if len(matches) != 1:
                print(f"[Patch] expected 1 backward() site in trainer.py, found {len(matches)}; skipping no_sync patch")
            else:
                indent = matches[0].group(1)
                replacement = "\n".join([
                    f"{indent}# === _cluster_no_sync_patch: only sync grads on the optimizer-step micro-batch ===",
                    f"{indent}if RANK != -1 and hasattr(self.model, \"require_backward_grad_sync\"):",
                    f"{indent}    _sync_grads = (ni - last_opt_step) >= self.accumulate",
                    f"{indent}    self.model.require_forward_param_sync = _sync_grads",
                    f"{indent}    self.model.require_backward_grad_sync = _sync_grads",
                    f"{indent}self.scaler.scale(self.loss).backward()",
                ])
                src = pattern.sub(lambda m: replacement, src, count=1)
                changed = True
                print("[Patch] Applied DDP no_sync patch")
        else:
            print(f"[Patch] DDP no_sync patch already applied: {trainer_py}")
        # _cluster_unused_params_patch: find_unused_parameters=True makes the DDP
        # reducer do per-parameter bookkeeping whose collective pattern depends on
        # the autograd graph of each rank (e.g. when the KD path is skipped or
        # disabled on one rank only). A detector uses every parameter in the
        # forward/GT-loss path, so False is safe and keeps the collective sequence
        # identical across ranks.
        if "_cluster_unused_params_patch" not in src:
            needle = "find_unused_parameters=not bool(self.args.compile),"
            if src.count(needle) == 1:
                src = src.replace(needle, "find_unused_parameters=False,  # _cluster_unused_params_patch", 1)
                changed = True
                print("[Patch] Applied find_unused_parameters=False patch")
            else:
                print(f"[Patch] expected 1 find_unused_parameters site, found {src.count(needle)}; skipping")
        # Allow compile=True to be overridden on resume (Ultralytics' allowed set omits it).
        if "_cluster_resume_compile_patch" not in src:
            needle = '"channels_last",'
            if src.count(needle) == 1:
                src = src.replace(needle, '"channels_last",\n                "compile",  # _cluster_resume_compile_patch', 1)
                changed = True
                print("[Patch] Applied resume-compile patch")
            else:
                print(f"[Patch] expected 1 channels_last entry in trainer.py, found {src.count(needle)}; skipping resume-compile patch")
        # Both DDP ranks construct the trainer at once; the exists()+unlink() pair on
        # results.csv races (loser raises FileNotFoundError and kills its rank).
        if "_cluster_csv_unlink_patch" not in src:
            if src.count("self.csv.unlink()") == 1:
                src = src.replace("self.csv.unlink()", "self.csv.unlink(missing_ok=True)  # _cluster_csv_unlink_patch", 1)
                changed = True
                print("[Patch] Applied csv-unlink race patch")
            else:
                print(f"[Patch] expected 1 csv.unlink site, found {src.count('self.csv.unlink()')}; skipping csv-unlink patch")
        if changed:
            backup = trainer_py + ".bak-cluster"
            if not os.path.exists(backup):
                open(backup, "w", encoding="utf-8").write(open(trainer_py, encoding="utf-8").read())
            open(trainer_py, "w", encoding="utf-8").write(src)
            print(f"[Patch] trainer.py updated (backup: {backup})")
    except Exception as e:
        print(f"[Patch] WARNING: could not apply DDP no_sync patch: {e}")


def _port_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.4) -> bool:
    """Return True if something is already accepting TCP connections on port."""
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _start_dashboard() -> None:
    """Start the training dashboard in a background daemon thread (master only)."""
    host = os.environ.get("DASHBOARD_HOST", "0.0.0.0")
    port = int(os.environ.get("DASHBOARD_PORT", "8766"))
    if _port_listening(port):
        print(f"[Dashboard] port {port} already listening - reusing existing dashboard "
              f"(expected at http://{host}:{port})")
        return
    try:
        from training_dashboard import serve
    except Exception as e:
        print(f"[Dashboard] Could not start dashboard: {e}")
        return

    t = threading.Thread(target=serve, args=(host, port), daemon=True, name="training-dashboard")
    t.start()
    print(f"[Dashboard] GUI available at http://{host}:{port} (auto-refreshes every 5s)")


_TRAINER_PATCHED = False


def _apply_trainer_patches() -> None:
    """Install BaseTrainer._do_train/_setup_ddp patches (idempotent, main() + tests)."""
    global _TRAINER_PATCHED
    if _TRAINER_PATCHED:
        return
    _TRAINER_PATCHED = True

    # Tensor-core friendly defaults for the Ampere/Blackwell laptop GPUs: TF32 matmuls and
    # cuDNN autotuning for the fixed 1280px training shapes (seed/data order stay fixed).
    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # benchmark restored ON: the only epoch-1 pass (KD-guard attempt) ran
        # with benchmark=True; the benchmark-off bisect crashed identically.
        torch.backends.cudnn.benchmark = True
        # Let this process use the whole GPU (allocator sizing/fragmentation is handled via
        # PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 in the launch environment).
        torch.cuda.set_per_process_memory_fraction(1.0)
    except Exception as e:
        print(f"[Perf] could not enable TF32/cuDNN benchmark: {e}")

    from ultralytics.engine import trainer as tr_trainer

    BaseTrainer = tr_trainer.BaseTrainer
    _orig_do_train = BaseTrainer._do_train

    def _do_train(self):
        # Force DDP across the cluster by default; CLUSTER_WORLD_SIZE=1 enables a
        # single-node (solo) run when the peer node is unavailable.
        self.world_size = max(1, int(os.environ.get("CLUSTER_WORLD_SIZE", "2")))
        if not isinstance(self.args.device, str):
            self.args.device = str(self.args.device)
        # Ultralytics splits the batch across ranks (batch // world_size). With batch=1 that
        # becomes 0 and the sampler crashes - keep at least one sample per rank.
        self.batch_size = max(self.batch_size, self.world_size)
        return _orig_do_train(self)

    BaseTrainer._do_train = _do_train

    # A second train() in the same process (teacher -> student -> rect fine-tune) re-enters
    # _setup_ddp(), which calls dist.init_process_group() again; PyTorch raises
    # "trying to initialize the default process group twice!" and Ultralytics never destroys
    # the group, so the student stage could never start. Make the repeat init a no-op while
    # keeping the device/accelerator setup of the original implementation.
    _orig_setup_ddp = BaseTrainer._setup_ddp

    def _setup_ddp(self):
        import torch.distributed as dist

        already = dist.is_available() and dist.is_initialized()
        if already and dist.get_world_size() != self.world_size:
            raise RuntimeError(
                f"[Patch] default process group already has world_size={dist.get_world_size()}, "
                f"cannot re-init for world_size={self.world_size}"
            )
        _init_pg = dist.init_process_group
        if already:
            dist.init_process_group = lambda *a, **k: None
        try:
            return _orig_setup_ddp(self)
        finally:
            if already:
                dist.init_process_group = _init_pg
            if already:
                print("[Patch] _setup_ddp: reusing the existing default process group")

    BaseTrainer._setup_ddp = _setup_ddp

    # Final evaluation: Ultralytics' rank 0 strips the optimizer from last.pt/best.pt
    # in place while every rank then validates best.pt. In a single node the
    # torch_distributed_zero_first() barrier is a GPU-stream collective: the worker
    # CPUs do not block on it, and on this cluster best.pt is on the master's disk
    # read by the workers over sshfs. Workers therefore opened best.pt mid-rewrite
    # and died with "PytorchStreamReader failed reading zip archive". Do the strip
    # atomically on rank 0 (temp file + os.replace), publish an error status with
    # one object broadcast (CPU-blocking on receivers), then let every rank validate
    # the finished checkpoint exactly like the stock final_eval().
    _orig_final_eval = BaseTrainer.final_eval

    def _final_eval(self):
        import torch.distributed as dist

        synced = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if not synced:
            return _orig_final_eval(self)

        from ultralytics.utils import LOGGER
        from ultralytics.utils.torch_utils import strip_optimizer

        status = [None]
        if dist.get_rank() == 0:
            def _atomic_strip(path, updates=None):
                tmp = path.with_name(path.name + f".stripping.{os.getpid()}.tmp")
                try:
                    ckpt = strip_optimizer(path, s=str(tmp), updates=updates)
                    os.replace(tmp, path)
                    return ckpt
                finally:
                    if tmp.exists():
                        try:
                            tmp.unlink()
                        except OSError:
                            pass

            try:
                ckpt = _atomic_strip(self.last) if self.last.exists() else {}
                if self.best.exists():
                    _atomic_strip(self.best, updates={"train_results": ckpt.get("train_results")})
            except Exception as e:
                status[0] = f"{type(e).__name__}: {e}"
        dist.broadcast_object_list(status, src=0)
        if status[0]:
            raise RuntimeError(f"[Patch] final_eval rank 0 failed: {status[0]}")

        model = self.best if self.best.exists() else None
        if model:
            LOGGER.info(f"\nValidating {model}...")
            self.validator.args.plots = self.args.plots
            self.validator.args.compile = False  # disable final val compile as too slow
            self.metrics = self.validator(model=model)
            self.metrics.pop("fitness", None)
            self.epoch += 1
            self.run_callbacks("on_fit_epoch_end")
            self.epoch -= 1

    BaseTrainer.final_eval = _final_eval


def main() -> None:
    # Must run before ultralytics.engine.trainer is imported (it patches trainer.py on disk).
    _apply_ddp_no_sync_patch()
    _apply_trainer_patches()

    # Start GUI dashboard on the master node (rank 0) only.
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        _start_dashboard()

    import advance_training as at

    at.main()


if __name__ == "__main__":
    main()
