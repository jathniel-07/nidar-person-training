#!/usr/bin/env python3
"""Benchmark a NIDAR student model on the Jetson Nano (Maxwell, 4 GB).

Usage (on the Nano):
  python3 bench_nano.py student_best.pt                 # PyTorch FP16
  python3 bench_nano.py model.engine                    # TensorRT engine
  python3 bench_nano.py model.onnx --imgsz 640 --iters 100

Reports mean/p50 FPS and peak GPU memory. Warmup 20 iters excluded.
"""
import argparse
import time

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help=".pt / .onnx / TensorRT .engine path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--half", action="store_true", help="FP16 (default on Nano builds)")
    args = ap.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    print(f"model: {args.model}  imgsz: {args.imgsz}")
    model = YOLO(args.model)
    half = args.half or str(args.model).endswith((".engine", ".onnx"))
    if torch.cuda.is_available():
        model.model.half() if half and hasattr(model.model, "half") else None
        torch.cuda.reset_peak_memory_stats()

    x = torch.zeros(1, 3, args.imgsz, args.imgsz, device=f"cuda:{device}" if device == 0 else "cpu")

    def _run(n):
        for _ in range(n):
            model.predict(source=x, imgsz=args.imgsz, device=device, half=half, verbose=False)

    # warmup
    _run(20)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    _run(args.iters)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fps = args.iters / dt
    mem = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0
    print(f"RESULT: {fps:.1f} FPS over {args.iters} iters ({dt:.2f}s), peak GPU mem {mem:.0f} MB")


if __name__ == "__main__":
    main()
