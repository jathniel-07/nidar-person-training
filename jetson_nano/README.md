# Jetson Nano (4 GB, 128-core Maxwell) — optimized training & deployment

Professional configuration for training/fine-tuning the NIDAR student
**on** Jetson Nano hardware, and for deploying the Nano-optimized student
there. The 128-core Maxwell GPU (472 GFLOPS FP16, 4 GB unified LPDDR4,
25.6 GB/s) dictates every choice below.

## Why a separate Nano configuration?

| Constraint | Consequence in this setup |
|---|---|
| 4 GB unified RAM (CPU+GPU share it) | Batch 2, cache **off** (stream from microSD/NVMe), workers 2, no teacher alongside |
| Maxwell: no tensor cores, no TF32 | AMP FP16 only; cuDNN benchmark **off** (deterministic algos, no autotune hangs); INT8 gains ~nothing on Maxwell — use FP16 TensorRT |
| JetPack-era PyTorch | `spawn` start method (forkserver proven fragile), validation in-process (workers=0) |
| Thermal/power (5–10 W) | Square 640² input (vs Pi-style rect 576×1024): fewer FLOPs, constant shapes, best FPS/accuracy point on Maxwell |

## The two workflows

### A. Train on a workstation, deploy on Nano (recommended)
Train exactly as in the main pipeline (workstation GPUs), export ONNX there,
build the TensorRT engine **on the Nano** (engines are device-specific):

```bash
# workstation:
python3 -c "from ultralytics import YOLO; YOLO('person_models/detector/run2/pt/student_best.pt').export(format='onnx', half=True, imgsz=640)"
scp student_best.onnx nano:~/

# on the Nano:
python3 bench_nano.py ~/student_best.onnx --imgsz 640        # PyTorch baseline
sudo trtexec --onnx=student_best.onnx --saveEngine=student.engine --fp16
python3 bench_nano.py ~/student.engine --imgsz 640           # TensorRT (fastest on Maxwell)
```

Expected student performance on Nano (measure with `bench_nano.py`): roughly
**8–18 FPS** FP16 depending on input size — 576×1024 rect trades a little
speed for range exactly as on Pi 5.

### B. Train/fine-tune on the Nano itself (`train_nano.py`)
For adapting the model to new Nano-collected footage or constrained
environments. **Prerequisites:** JetPack-compatible PyTorch + Ultralytics
installed on the Nano, and the prebuilt distill dataset copied over
(teacher pseudo-labelling is *not* run on-device — the teacher doesn't fit
alongside training in 4 GB, and its knowledge is already in the labels):

```bash
# workstation: build distill once with the main pipeline, then copy it over
rsync -av datasets/distill/ jetson-nano:~/nidar-person-training/datasets/distill/

# on the Nano:
python3 jetson_nano/train_nano.py --print-config   # verify resolved config first
python3 jetson_nano/train_nano.py --yes            # batch2 · 640² · 100ep · AMP FP16 · workers2
python3 jetson_nano/train_nano.py --yes --nano-imgsz=512 --nano-batch=2 --nano-epochs=60
```

Nano training defaults (all overridable via `--nano-*` flags or env):

| Knob | Default | Why |
|---|---|---|
| `NANO_BATCH` | 2 | Activation memory at 640² with unified RAM |
| `NANO_IMGSZ` | 640 (square) | Constant shapes; best Maxwell FPS point |
| `NANO_EPOCHS` | 100 | Fine-tune scale; workstation runs use 120–200 |
| `NANO_WORKERS` | 2 (persistent, spawn) | Decode throughput without RAM duplication |
| KD | **off** on-device | Teacher doesn't fit; distill labels carry its knowledge |
| AMP | FP16 on, TF32 off, benchmark off | Maxwell native precision path |
| Validation | in-process (`workers=0`) | No spawn memory spike at epoch end |

## What will NOT work on Nano (and why)
- **Teacher training or pseudo-labelling** — 57M params + 1280² activations +
  optimizer state exceed practical 4 GB training budgets; do it on GPUs.
- **INT8 TensorRT** — Maxwell has no INT8 tensor acceleration; FP16 is the path.
- **Rect 576×1024 at batch >2** — variable shapes + unified-memory pressure;
  square 640 is the reliable Nano operating point.

## Files
- `train_nano.py` — on-device training entrypoint (wraps the main pipeline
  with Nano-safe defaults; `--print-config` to inspect)
- `bench_nano.py` — inference FPS + peak-memory measurement for `.pt`/`.onnx`/`.engine`
