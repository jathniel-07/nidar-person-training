"""Cluster launcher wrapper around advance_training.py (2-node GPU cluster).

For local rank 0 (master): RANK=0 WORLD_SIZE=2 LOCAL_RANK=0 MASTER_ADDR=<local_ip> MASTER_PORT=<port>
For remote rank 1:        RANK=1 WORLD_SIZE=2 LOCAL_RANK=0 MASTER_ADDR=<local_ip> MASTER_PORT=<port>

Forces the Ultralytics BaseTrainer into cross-process DDP (world_size=2) so gradients are
aggregated between the two laptops over NCCL (TCPStore rendezvous on MASTER_ADDR:MASTER_PORT).

Also starts a lightweight local web dashboard for observing training metrics.
"""

import os
import re
import threading


def _apply_ddp_no_sync_patch() -> None:
    if os.environ.get("CLUSTER_DISABLE_NO_SYNC_PATCH", "").strip().lower() not in ("", "0", "false", "no"):
        print("[Patch] no_sync patch DISABLED via CLUSTER_DISABLE_NO_SYNC_PATCH (epoch-end desync bisect)")
        return
    """Make Ultralytics DDP skip gradient all-reduce on gradient-accumulation micro-batches.

    Ultralytics' trainer calls ``loss.backward()`` on every micro-batch, so PyTorch DDP
    all-reduces the full gradient (228 MB for YOLO11x) over the 1 GbE link every step even
    though the optimizer only steps every ``accumulate`` micro-batches. That saturates the
    link (~100 MB/s) and throttles training. Toggling ``require_*_sync`` off except on the
    optimizer-step micro-batch (exactly what ``DDP.no_sync()`` does) is mathematically
    equivalent -- accumulated local gradients are averaged once at the optimizer step instead
    of being averaged then summed -- but removes ~accumulate x redundant all-reduces.
    Idempotent; patches the installed ultralytics trainer.py in place (backup kept alongside).
    """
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
        changed = False
        if "_cluster_no_sync_patch" not in src:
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
        # Allow compile=True to be overridden on resume (Ultralytics' allowed set omits it).
        if "_cluster_resume_compile_patch" not in src:
            needle = '"channels_last",'
            if src.count(needle) == 1:
                src = src.replace(needle, '"channels_last",\n                "compile",  # _cluster_resume_compile_patch', 1)
                changed = True
                print("[Patch] Applied resume-compile patch")
            else:
                print(f"[Patch] expected 1 channels_last entry in trainer.py, found {src.count(needle)}; skipping resume-compile patch")
        if changed:
            backup = trainer_py + ".bak-cluster"
            if not os.path.exists(backup):
                open(backup, "w", encoding="utf-8").write(open(trainer_py, encoding="utf-8").read())
            open(trainer_py, "w", encoding="utf-8").write(src)
            print(f"[Patch] trainer.py updated (backup: {backup})")
    except Exception as e:
        print(f"[Patch] WARNING: could not apply DDP no_sync patch: {e}")


def _start_dashboard() -> None:
    """Start the training dashboard in a background daemon thread (master only)."""
    host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    port = int(os.environ.get("DASHBOARD_PORT", "8765"))
    try:
        from training_dashboard import serve
    except Exception as e:
        print(f"[Dashboard] Could not start dashboard: {e}")
        return

    t = threading.Thread(target=serve, args=(host, port), daemon=True, name="training-dashboard")
    t.start()
    print(f"[Dashboard] GUI available at http://{host}:{port} (auto-refreshes every 5s)")


def main() -> None:
    # Must run before ultralytics.engine.trainer is imported (it patches trainer.py on disk).
    _apply_ddp_no_sync_patch()

    # Tensor-core friendly defaults for the Ampere/Blackwell laptop GPUs: TF32 matmuls and
    # cuDNN autotuning for the fixed 1280px training shapes (seed/data order stay fixed).
    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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
        # Force DDP across the cluster (2 processes: local laptop + remote laptop).
        self.world_size = 2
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

    # Start GUI dashboard on the master node (rank 0) only.
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        _start_dashboard()

    import advance_training as at

    at.main()


if __name__ == "__main__":
    main()
