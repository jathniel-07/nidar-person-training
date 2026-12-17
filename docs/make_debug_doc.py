#!/usr/bin/env python3
"""Generate docs/DEBUG_EXPLAINED.docx - the complete debugging story."""
import os
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Inches, RGBColor

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(10.5)
for i in range(1, 4):
    hs = doc.styles[f"Heading {i}"]
    hs.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

t = doc.add_heading("Debugging the NIDAR Training Cluster", level=0)
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Every error we hit, how we found it, why it happened, and the fix —\n"
              "written as a guided story for a first-year aerospace student.\n"
              "Companion detail: docs/ERROR_LOG.md (same events, evidence-table form).")
r.italic = True
doc.add_paragraph("Cluster: worker1 + worker2 (RTX 4070 each, ranks 0/1) + master laptop "
                  "(dataset host, dashboard, RTX 5050). Period: 15–17 December 2026. "
                  "Stack: Python 3.14 · PyTorch 2.14 · Ultralytics 8.4.183 · NCCL 2.30.7.")

doc.add_heading("1. The story in one page", level=1)
doc.add_paragraph(
    "The teacher model trained beautifully for 66 epochs. Then the student stage — "
    "the small model meant for the Raspberry Pi — crashed in a new way every single "
    "attempt, always at the end of epoch 1. Over three days we chased sixteen distinct "
    "bugs. Some were classic (out-of-memory, driver mismatch, firewall rules). One — "
    "the epoch-end desync, ERR-10 — survived seven different attempted fixes and is "
    "still being hunted. This document explains each bug the way it actually unfolded: "
    "what we observed, what we guessed, how we tested the guess, and what the evidence "
    "finally proved. The pattern to learn is the method itself: hypothesize → make one "
    "change → measure → keep or discard. Never change two things at once unless you are "
    "in a hurry (we sometimes were, and it cost us a confounded result).")

doc.add_heading("2. Concepts you need first (5-minute primer)", level=1)
bullets = [
    ("DDP ranks & collectives. ",
     "Training runs as two processes (rank 0 on worker1, rank 1 on worker2). Each sees half of "
     "every batch. Before each optimizer step, gradients must be averaged across ranks — called an "
     "all-reduce. Every collective either side performs gets a sequence number (SeqNum). Both ranks "
     "must perform collectives in the exact same order; if rank 0's #3965 is an all-reduce while "
     "rank 1's #3965 is a broadcast, the operations can never match and both hang until a watchdog "
     "timer (here 600s–3600s) kills the job and dumps diagnostics."),
    ("VRAM vs RAM. ",
     "VRAM (GPU memory, 12 GB) holds the model and activations — running out (CUDA OOM) raises "
     "torch.OutOfMemoryError in whichever line tries to allocate. RAM (system memory, 14 GB) holds "
     "the Python process, dataloader workers and page cache — running out makes the Linux kernel "
     "OOM-killer SIGKILL a process outright, often with no Python traceback at all. Telling these "
     "apart (dmesg vs Python traceback) was half the battle."),
    ("Dataloader workers & forkserver/spawn. ",
     "Images are decoded by helper worker processes so the GPU never waits. Python starts them via "
     "a 'forkserver' (a long-lived process that forks workers) or 'spawn' (fresh interpreter per "
     "worker). If a worker dies or stalls, the main process blocks forever waiting for its next "
     "batch — silently. That silence is a fingerprint."),
    ("Knowledge distillation (KD) memory. ",
     "Our student learns from a frozen 57M-parameter teacher running beside it. Teacher activations "
     "at 1280px, plus feature-alignment (CWD) tensors, can spike VRAM on dense batches — exactly "
     "at epoch tail when allocator fragmentation peaks."),
    ("FlightRecorder & faulthandler. ",
     "FlightRecorder (TORCH_NCCL_TRACE_BUFFER_SIZE) records every collective with its Python stack; "
     "on timeout it prints both ranks' pending operations. Faulthandler (SIGUSR1) dumps every "
     "thread's Python stack on demand — perfect for 'where is the stuck rank actually stuck?'."),
    ("The epoch-to-validation transition. ",
     "At each epoch end the trainer broadcasts EMA buffers (~290 small broadcasts), runs validation "
     "with distributed gather operations, saves checkpoints, then broadcasts a stop flag. It is the "
     "most collective-dense moment of the epoch — and where every student attempt died."),
]
for bold, rest in bullets:
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(bold); r.bold = True
    p.add_run(rest)

doc.add_heading("3. The bugs, one by one", level=1)
doc.add_heading("ERR-01 · Validation RAM OOM (teacher epoch 39)", level=2)
doc.add_paragraph(
    "Symptom: worker2's rank vanished during validation; kernel dmesg showed "
    "'Out of memory: Killed process … python'. Investigation: Ultralytics builds the validation "
    "loader with workers×2 while the 10 train workers are still resident — 30 processes on a "
    "14 GB node. Fix: patched the venv to cap validation workers at the train count "
    "(workers*2 → workers) and trimmed worker2 to 8. Lesson: read dmesg first; the kernel log "
    "is the ground truth for RAM kills.")

doc.add_heading("ERR-02 · Worker reboot → 3-hour hang", level=2)
doc.add_paragraph(
    "Worker2 rebooted mid-epoch (cause lost with its journal). Rank 0 sat in an NCCL all-reduce "
    "until the 3-hour watchdog fired — elapsed time in the log jumped 9:51 → 3:09:52, the tell-tale "
    "sign. Fix: treat 'peer process gone' as a fast-fail signal (the 24×7 guardian now detects it "
    "in ~2 minutes), and wait — a rebooted worker needs its route/sshfs/GPU locks restored, now "
    "automated by systemd units.")

doc.add_heading("ERR-03 · GUI blind to worker2 (firewall)", level=2)
doc.add_paragraph(
    "The dashboard reported 'Connection refused' to worker2. `nft list ruleset` revealed "
    "NetworkManager shared-mode REJECT rules in the FORWARD chain (1.79M packets rejected) — my "
    "earlier nft attempts had silently failed on syntax. Fix: correct accept rules inserted at the "
    "top of the chain + the worker's GPU agent. Lesson: verify firewall state with the actual "
    "counters, and never trust a command that printed nothing.")

doc.add_heading("ERR-04 · NVML driver/library mismatch", level=2)
doc.add_paragraph(
    "nvidia-smi died with 'Driver/library version mismatch (595.112 vs kernel 595.84)' and later "
    "model.to('cuda') asserted in PyTorch's peer-access probe — yet training ran fine (torch CUDA "
    "doesn't need NVML). An apt upgrade had updated userspace libs without a reboot "
    "(/var/run/reboot-required existed). Fix: rebooted worker2 into the matched driver; added a "
    "torch-based fallback in the GPU agent meanwhile.")

doc.add_heading("ERR-05 · Pseudo-labelling race between ranks", level=2)
doc.add_paragraph(
    "Every rank rebuilt the shared distill dataset at the same time: one rank's rmtree deleted "
    "files the other was writing. Fix: only rank 0 builds; it publishes a token marker other ranks "
    "poll for; plus a guarded reuse shortcut so relaunches skip a 28-minute rebuild when inputs "
    "provably match. Verified live in the log handshake.")

doc.add_heading("ERR-06/07 · process-group lifecycle bugs", level=2)
doc.add_paragraph(
    "Two crashes from the same root misunderstanding: PyTorch forbids initializing the default "
    "process group twice, and Ultralytics never destroys it. (a) The student stage — the second "
    "train() call in the process — would have died instantly; fixed by reusing the existing group "
    "in _setup_ddp. (b) With --trust-teacher the teacher never trains, so standalone validation ran "
    "with RANK set but no group ever created — gather_stats crashed; fixed by initializing the "
    "group lazily in safe_val() when the launcher env says multi-rank.")

doc.add_heading("ERR-08 · rank1 races rank0's dataset rebuild", level=2)
doc.add_paragraph(
    "Rank1 crashed with FileNotFoundError on data_merged.yaml: rank0 rmtree-rebuilds datasets/merged "
    "at startup and rank1 arrived during the window. Fix: rank1 waits until the YAMLs exist and are "
    "mtime-stable for 15s (the real merge writes them last) before proceeding.")

doc.add_heading("ERR-09 · KD callback vs DDP wrapper", level=2)
doc.add_paragraph(
    "First student start: 'DistributedDataParallel' object has no attribute 'model'. Our KD callback "
    "assumed the unwrapped model; DDP hands it a wrapper (.module). Fix: unwrap once at the callback "
    "boundary for pair-detection, init_criterion, criterion assignment and teardown — assignment must "
    "land on the wrapped module or the loss silently ignores KD. Verified with a fake-DDP-wrapped "
    "real model before relaunching.")

doc.add_heading("ERR-10 · The epoch-end desync (the big hunt)", level=2)
doc.add_paragraph(
    "Symptom, every student attempt, all configs: epoch 1 trains fully, then at the "
    "epoch→validation transition one rank stalls silently for 600–3600s (no collectives enqueued, "
    "no traceback, no OOM) while its peer waits in the next collective; the watchdog dumps and "
    "both die. No student checkpoint was ever saved — until the KD guard landed (below).")

doc.add_heading("How we read the dumps", level=3)
doc.add_paragraph(
    "FlightRecorder counts are the Rosetta stone. Example (one attempt): both ranks 'completed 3964' "
    "in lockstep. Rank1's #3965 was BROADCAST(16) — stack: trainer.validate() line 942, the EMA-buffer "
    "sync loop. Rank0's #3965 was ALLREDUCE(2403028) — a gradient sync. Same sequence number, different "
    "operations ⇒ the sequences diverged by exactly one collective inside epoch 1. Rank0 then enqueued "
    "only #3966/#3967 in the next ten minutes. Whoever lags alternates by attempt — the signature of a "
    "load-dependent stall, not a deterministic code path. A later attempt inverted it (rank1 ahead at "
    "the gather, #4255), proving the stall is in the train-loop tail, before validation is even reached.")

doc.add_heading("Attempt-by-attempt bisect (one variable at a time)", level=3)
rows = [
    ("KD off", "Still crashes, identical SeqNum 3965", "KD presence exonerated"),
    ("no_sync patch OFF", "Passes EMA broadcasts, crashes at validator gather (#4255)", "Patch affects *where* it surfaces, not the stall"),
    ("Persistent dataloader workers", "Identical crash", "Per-epoch respawn exonerated"),
    ("Val loader workers=0", "Identical crash", "Val spawn exonerated"),
    ("spawn start-method + workers=2", "Crash (other rank lags)", "Forkserver exonerated"),
    ("workers=0 (in-process load)", "Crash — but a captured traceback finally appears:", "See smoking gun below"),
]
table = doc.add_table(rows=1, cols=3)
table.style = "Light Grid Accent 1"
hdr = table.rows[0].cells
for i, h in enumerate(["Change", "Result", "Lesson"]):
    hdr[i].text = h
for a, b, c in rows:
    cells = table.add_row().cells
    cells[0].text, cells[1].text, cells[2].text = a, b, c

doc.add_paragraph(
    "The smoking gun finally surfaced in worker2's *own* log (the shared log's tee buffering had "
    "hidden it in every earlier attempt): `torch.OutOfMemoryError` inside the KD aligner's kl_div "
    "at 384 MiB allocation with only 370 MiB free — the rank died mid-backward at epoch tail, exactly "
    "where allocator fragmentation and dense batches peak. Three historical OutOfMemoryError traces "
    "were sitting in that log the whole time.",
    style="List Bullet")
doc.add_paragraph(
    "Fix: wrap the entire KD loss computation in a CUDA-OOM guard — on OOM, free memory, disable KD "
    "for the rest of the run, and continue on ground-truth loss. A rank must never die from an "
    "auxiliary loss. Result: first completed student epoch (checkpoint saved; master-evaluated "
    "P 0.276 · R 0.245 · mAP50 0.152 — a normal epoch-1 baseline).",
    style="List Bullet")
doc.add_paragraph(
    "Why earlier attempts at batch 16/chunk 4 showed the lag pattern without an obvious OOM: "
    "fragmentation peaks vary by attempt; sometimes the rank died by OOM, sometimes it merely "
    "thrashed swap in dataloader/next() for 10+ minutes (the stall), and either way the peer timed "
    "out at the next collective. The guard + workers=0 + 3600s timeout + local NVMe copies together "
    "removed every observed lag mechanism. Honest status: epoch 1 now passes repeatedly; the "
    "epoch-tail stall mechanism is mitigated at every known layer, with faulthandler per-rank files "
    "armed if it ever recurs.")
doc.add_paragraph(
    "Two later finds in the same area: (1) a TOCTOU race in Ultralytics trainer init — both ranks "
    "unlink() the same results.csv when it pre-exists; loser crashes at startup (fixed with "
    "missing_ok=True in our patcher). (2) A guardian false-positive (single miscounted probe killed "
    "a healthy rank) — fixed with two-cycle debounce and probe-parse hardening; the guardian's "
    "heartbeat verdicts never execute without a concurrent anomaly.")

doc.add_heading("ERR-11 · Why the rate fluctuates (63 → 16 img/s)", level=2)
doc.add_paragraph(
    "Windowed rates swing wildly because stalls dominate the average: nine ~20s freezes per epoch "
    "(one 61s cluster) from RAM/swap pressure in dataloader workers, layered over steady compute "
    "variance from KD teacher bursts (every 2nd batch) and dense-batch spikes (up to 888 instances). "
    "Best bursts reach ~63 img/s at batch 16; stall windows drop to 10–23 img/s. Fixes applied: local "
    "NVMe dataset copies (sshfs reads were ~35 MB/s with spikes), workers tuned to RAM, 16 GB swap "
    "safety net, batch 32 tested (KD OOM at that size — reverted to 16 with the guard).")

doc.add_heading("ERR-12 · Epoch-1 validation-spawn RAM OOM", level=2)
doc.add_paragraph(
    "At batch 16 + disk-cache + 8 workers, worker2's main process (9.1 GB RSS) was kernel-killed "
    "spawning validation workers; the peer's forkserver spawn then failed with 'pickle data was "
    "truncated' — a downstream effect, repeatedly misread early on as a primary bug. Fix: workers "
    "down to the configured 0–4, cache off (local NVMe is fast enough that .npy caching is not worth "
    "its RAM), swap as backstop. Lesson: when both ranks show spawn errors, ask who died first.")

doc.add_heading("ERR-13 · The guardian killed a healthy run (v1)", level=2)
doc.add_paragraph(
    "Our own watchdog's first live incident: during the post-restart merge phase (GPUs legitimately "
    "0%), GPU-idle fired, the local model chose kill_leftovers, and it SIGKILLed the healthy starting "
    "rank — twice. Fixes: kill_leftovers removed from the model's action allowlist (executor-internal "
    "only), stage-aware suppression (no idle/stall alerts outside training stages), 20-min post-restart "
    "grace, and a global 15-min mutation cooldown. The guardian now proves itself by staying quiet.")

doc.add_heading("ERR-14/15/16 · Smaller traps worth knowing", level=2)
doc.add_paragraph(
    "Bind-mounting a local copy over an sshfs directory is refused by the kernel — the workaround "
    "(per-rank local YAML pointing at an NVMe copy) is cleaner anyway. The master laptop's IPv6 route "
    "flaps, killing TLS to GitHub/Ollama registries mid-download — the guardian therefore runs a "
    "fully-local model and degrades to deterministic rules offline. And after every crash, orphaned "
    "dataloader workers linger holding GPU contexts: always clean trees with exact bracket-pattern "
    "pkill (never bare patterns that match your own shell) and verify pgrep==0 before relaunching.")

doc.add_heading("4. The diagnostic toolkit (what each tool answers)", level=1)
tools = [
    ("dmesg / journal (timestamped)", "Was a process OOM-killed, segfaulted, or is the NIC/driver complaining? Negative results are evidence too."),
    ("FlightRecorder (TORCH_NCCL_TRACE_BUFFER_SIZE)", "Which collective hung, on which rank, called from which line? The SeqNum arithmetic does the rest."),
    ("Faulthandler SIGUSR1", "Where is a hung Python thread actually stuck? Dump per-rank to separate files or interleaving garbles them."),
    ("Dashboard APIs (/api/data, /api/status)", "One-shot truth: phase, stage, GPU/RAM per node — faster than three ssh sessions."),
    ("Per-rank own logs", "The shared log's tee buffering hides traces (worker2 lost three OOMs this way). Always grep the rank's own log after a death."),
    ("Bisect discipline", "One variable per attempt, with the config written into the shared log banner so the next reader knows exactly what ran."),
]
for bold, rest in tools:
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(bold + " — "); r.bold = True
    p.add_run(rest)

doc.add_heading("5. Current state & next steps", level=1)
doc.add_paragraph(
    "Student training runs with: KD OOM guard, csv-unlink race patch, workers=0 in-process loading, "
    "spawn start method, persistent train workers where used, validation off in-training with "
    "master-node snapshot evaluation + overfit guard, 3600s NCCL timeout, and the guardian supervising. "
    "Epoch 1 completes and checkpoints; the master validator tracks best-epoch selection from there. "
    "Remaining open threads: re-enabling in-training validation once the epoch-tail stall is fully "
    "characterised, upgrading the guardian's local model (downloads pending a healthy route), and the "
    "GitHub scope approval for account cleanup. The full evidence trail lives in docs/ERROR_LOG.md; "
    "setup and architecture in docs/PIPELINE_AND_SETUP.md.")

doc.add_heading("6. Glossary — every term used in these documents, in plain language", level=1)
doc.add_paragraph(
    "Grouped for lookup while reading. 'Plainly' = the one-sentence version; "
    "'In this project' = what it concretely refers to here.")
gloss_groups = [
    ("Distributed training", [
        ("DDP (DistributedDataParallel)", "Plainly: the same model training simultaneously on several GPUs/processes, kept in sync. In this project: two processes (ranks) on two PCs, each holding a full copy of the model."),
        ("Rank", "Plainly: a process's ID number inside the group. Here rank 0 = worker1, rank 1 = worker2. Logs prefix lines with [rank0]/[rank1] so you can tell who said what."),
        ("World size", "Plainly: how many ranks exist in total. Here: 2."),
        ("Rendezvous / TCPStore", "Plainly: the meeting point where ranks introduce themselves before training. Rank 0 opens a small key-value server (TCPStore on :29500); rank 1 connects to it. If rank 1 starts first or rank 0 died, you get 'connection refused'."),
        ("Process group", "Plainly: the club membership for collectives. Created once by init_process_group; PyTorch forbids creating it twice in one process (ERR-06) — our launcher reuses the existing group."),
        ("Collective operations", "Plainly: operations that involve every rank at once, executed in strict order on all of them: all-reduce (sum and share), broadcast (one rank sends, all receive), gather (all send, one collects), reduce (like gather but combined), barrier (everyone waits)."),
        ("All-reduce", "Plainly: every rank contributes a tensor (usually gradients, ~9.6 MB here); everyone receives the average. This is the heartbeat of DDP — it happens at every optimizer step and is the most common collective in the logs."),
        ("SeqNum (sequence number)", "Plainly: NCCL numbers every collective per process group: 1st, 2nd, 3rd… Both ranks must perform the identical sequence. If rank A's #3965 is an all-reduce and rank B's #3965 is a broadcast, they can never match — the signature we saw in every ERR-10 crash. Comparing 'last enqueued' vs 'last completed' work per rank tells you exactly where sequences diverged."),
        ("Watchdog timeout", "Plainly: a timer per collective (600s in diagnostics, 3600s in production config, 10800s stock). Expiry triggers a FlightRecorder dump and process teardown. A hung peer looks identical to a crashed peer — both manifest as timeouts."),
        ("FlightRecorder", "Plainly: NCCL's black-box flight recorder (TORCH_NCCL_TRACE_BUFFER_SIZE). It remembers recent collectives with their Python call stacks and prints them on timeout — how we proved which code path issued the mismatched broadcast."),
        ("Gradient accumulation / accumulate", "Plainly: seeing several micro-batches before stepping the optimizer (batch 16 with nbs=64 → accumulate 4). Warmup ramps this number from 1 to its target over the first epochs — the ramp arithmetic was a prime ERR-10 suspect, exonerated by experiment."),
        ("No-sync patch", "Plainly: our optimization — only synchronize gradients on the micro-batch that actually steps the optimizer, instead of every micro-batch. Mathematically identical result, ~accumulate× less network traffic; crucial on 1 GbE."),
        ("Barrier", "Plainly: everyone waits until all ranks arrive. Cheap sanity sync; also itself a collective, so it cannot fix already-diverged sequences."),
    ]),
    ("Models, loss and knowledge distillation", [
        ("Teacher / student", "Teacher = large accurate model (YOLO11x, 57M params) trained first. Student = tiny deployable model (custom YOLO11n-P2, ~3M) trained second, guided by the teacher."),
        ("Pseudo-label", "A label produced by a model's prediction rather than a human. Here: teacher boxes added to training images where they don't duplicate ground truth."),
        ("Distill dataset", "The training set after pseudo-labelling: ground-truth boxes always kept, teacher boxes added with two-zone confidence rules."),
        ("KD (knowledge distillation)", "Training the student to match the teacher's outputs/features, not just the final answers. Three losses here: CWD, logit, DFL (next entries)."),
        ("CWD (channel-wise distillation)", "An extra loss aligning student and teacher feature maps channel-by-channel (KL divergence per channel, foreground-weighted), via small 1×1 projector modules ('aligner') added to the optimizer after DDP wrapping."),
        ("Logit distillation (BCKD)", "Matching the student's classification heatmaps to the teacher's with binary cross-entropy, weighted by teacher foreground confidence."),
        ("DFL distillation", "Matching bounding-box distribution predictions: both models output a probability distribution per box edge; KL divergence between student and (stride-rescaled) teacher distributions."),
        ("KL divergence / BCE", "KL: how much one probability distribution differs from another. BCE (binary cross-entropy): the standard classification mismatch measure. Both are pure tensor math — they allocate memory, hence the OOM site."),
        ("Feature stride / effective stride", "Stride = downsampling factor (an output cell covers stride×stride input pixels). Teacher sees images upscaled ×1.25, so its effective stride = stride/1.25 — KD pairs student/teacher feature scales by matching effective strides."),
        ("Hooks", "Callbacks registered on neural-network layers that snapshot activations during forward passes — how KD captures intermediate features without modifying the model code."),
        ("EMA (exponential moving average)", "A shadow copy of weights updated slowly (decay ~0.999). Usually evaluated for metrics. Before validation, validate() broadcasts EMA buffers rank0→all: ~290 small collectives (the ERR-10 mismatch point)."),
        ("mAP50 / mAP50-95", "Mean average precision: area under precision-recall curve. '@50' = IoU≥0.50 only; '@50-95' averages IoU thresholds 0.50…0.95 (stricter localization). Our teacher: 0.638 / 0.327 (val)."),
        ("Precision / recall", "Precision: of everything flagged, how much was real. Recall: of everything real, how much was flagged. We run precision-heavy (0.75 vs 0.58) — the model rarely cries wolf but misses ~42% of persons, mostly tiny aerial ones."),
        ("IoU / NMS", "IoU (intersection-over-union): box overlap quality 0..1. NMS (non-max suppression): post-processing that deletes duplicate boxes."),
        ("Rect training / letterboxing", "Rect: batches grouped by aspect ratio, rectangular tensors (576×1024) instead of padded squares. Faster + less wasted compute; means input shapes vary batch-to-batch."),
        ("Mosaic", "Training augmentation compositing 4 images into one tile; disabled in the final close_mosaic epochs so the model sees clean single images before deployment."),
        ("SAHI slicing", "Tiling large images into zoomed crops for training, so a 12px person becomes a learnable 24px+ object in a crop."),
    ]),
    ("Data loading & OS processes", [
        ("Dataloader worker", "A helper process that reads/decodes/augments images in parallel so the GPU never waits. If a worker stalls or dies, the main process blocks silently on the next batch — no traceback."),
        ("Forkserver vs spawn", "Two ways to start workers. Forkserver: a server process forks workers (fast, but carries parent state incl. CUDA context — spawn handshakes were implicated in hangs). Spawn: fresh interpreter per worker (slower start, cleaner isolation). We forced spawn."),
        ("Persistent workers", "Workers stay alive across epochs instead of being respawned each epoch. Removes per-epoch spawn cost — but first-use spawn still happens at first iteration."),
        ("Prefetch", "Workers prepare upcoming batches ahead of time into a queue (factor 4 for train). Smooths jitter; also holds decoded tensors in RAM."),
        ("Sampler / shard", "DistributedSampler deals interleaved indices to ranks (rank0: even, rank1: odd, shuffled per epoch); lengths must match or iteration counts diverge."),
        ("VRAM OOM vs RAM OOM", "VRAM OOM (CUDA): PyTorch allocation fails → Python exception, blame the allocating line. RAM OOM (kernel): Linux SIGKILLs a process → no traceback, evidence only in dmesg/journal. Confusing the two wasted early diagnosis rounds."),
        ("Swap / thrash", "When RAM fills, Linux pages cold memory to a swap file. If the working set keeps touching swapped pages ('thrash'), steps take 100× longer — the ~20s stall signature."),
        ("Page cache", "Kernel-kept copies of recently read file data in spare RAM. First read of cold files is slow; the cache makes repeats fast — until memory pressure evicts it."),
        ("Semaphore leak", "Multiprocessing synchronization objects in /dev/shm; killed workers can leak them (resource_tracker normally cleans up). Checked and found clean (0 leaked) — ruled out here."),
        ("Forkserver handshake (answer_challenge)", "The auth exchange when a worker connects to the forkserver. Faulthandler once caught a main thread blocked exactly here during a val-loader spawn — slow, but it recovered in that instance."),
    ]),
    ("Systems, network & operations", [
        ("sshfs / same-path mount", "A filesystem over SSH. Both workers mount the master's project at the identical absolute path so code paths match on every node. bind-mounting over it is kernel-refused (ERR-14) — hence per-rank local copies instead."),
        ("NVML", "NVIDIA Management Library behind nvidia-smi. Userspace/kernel-version mismatch (after an apt upgrade without reboot) breaks nvidia-smi and torch's peer-access probe while training still works (ERR-04)."),
        ("cuDNN benchmark mode", "PyTorch asks cuDNN to empirically time algorithms per input shape. With rect training's many shapes, a pathological autotune search was a prime stall suspect (disabled in current config; exoneration pending final verdict)."),
        ("TF32 / channels_last", "Tensor-core fast paths: reduced-precision matmul (TF32) and NHWC memory layout for convolutions. Speed defaults on modern NVIDIA GPUs; kept on."),
        ("NIC offloads (GRO/EEE/MTU)", "Gro/GSO/TSO offloads can corrupt/mis-segment traffic on some Realtek drivers; EEE (energy-efficient Ethernet) adds wake latency; MTU mismatch fragments. All normalized on both workers during ERR-10 diagnosis (CRC errors were present, then clean)."),
        ("TOCTOU race", "Time-of-check to time-of-use: check exists() passes on both ranks, then both unlink() — the second raises FileNotFoundError. Fixed with missing_ok=True (permanent patch)."),
        ("Faulthandler / SIGUSR1", "Python's crash-dump facility: signal USR1 → all thread stacks printed (to a file handle we set per-rank, avoiding shared-log interleave garbling)."),
        ("Tee buffering", "Piping output through `tee` block-buffers it: per-rank logs lag reality and can lose buffered tracebacks on SIGKILL — which is how three KD OOMs hid in worker2's own log while the shared log looked clean."),
        ("Guardian / allowlist", "Our 24×7 monitor: deterministic probes → local LLM diagnosis → only predefined safe actions (restart rank, remount, restart agents) under cooldowns and hourly caps. Heartbeat verdicts never execute without a concurrent anomaly."),
        ("OOM guard (KD)", "try/except around the KD loss computation: on CUDA OOM, free memory and disable KD for the rest of the run instead of killing the rank. The single most important fix of the project."),
    ]),
]
for group, terms in gloss_groups:
    doc.add_heading(group, level=2)
    for bold, rest in terms:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(bold + " — "); r.bold = True
        p.add_run(rest)

doc.add_heading("7. ERR-10 continued: the full attempt chronology", level=1)
doc.add_paragraph(
    "After the first version of this document, the hunt continued through five more controlled "
    "attempts. The table below is the whole story — each row changes exactly one variable, which "
    "is what makes the pattern readable. Read the 'SeqNum' column: it is the sequence number of "
    "the collective that hung, and identical numbers across different configs are the fingerprint "
    "of a deterministic code path, not random network luck.")
rows2 = [
    ("FlightRecorder capture (patch ON, batch16, KD on)", "Rank1 ahead at EMA broadcast #3965; rank0 stuck after #3967 for 600s", "First hard evidence: counts matched to #3964, then diverged"),
    ("Bisect 1: KD OFF", "Identical crash, same SeqNum 3965", "KD presence exonerated"),
    ("Bisect 2: no_sync patch OFF", "Progressed past EMA broadcasts; diverged at validator gather (#4255), other rank lagging", "Patch changes *where* it surfaces, not the stall"),
    ("Bisect 3: persistent workers", "Identical gather crash", "Respawn exonerated"),
    ("Bisect 4: val workers=0", "Identical crash", "Val spawn exonerated"),
    ("spawn start-method + workers=2", "Crash, lagging side flips", "Forkserver exonerated"),
    ("workers=0 (in-process load)", "Fastest yet (71 img/s) — still crashes at epoch end", "Worker processes exonerated"),
    ("KD-guard attempt (batch16, chunk2)", "EPOCH 1 COMPLETES + checkpoint saved", "See smoking gun below"),
]
table2 = doc.add_table(rows=1, cols=3)
table2.style = "Light Grid Accent 1"
hdr = table2.rows[0].cells
for i, h in enumerate(["Attempt (one change)", "Outcome", "Lesson"]):
    hdr[i].text = h
for a, b, c in rows2:
    cells = table2.add_row().cells
    cells[0].text, cells[1].text, cells[2].text = a, b, c

doc.add_heading("The smoking gun (why rank1 kept dying first)", level=2)
doc.add_paragraph(
    "Worker2's own log — not the shared log, whose buffering had hidden it — contained three "
    "identical traces: torch.OutOfMemoryError inside the KD aligner's kl_div, trying to allocate "
    "384 MiB with only ~370 MiB free. Rank1 (worker2) runs ~2 GB hotter on VRAM than worker1 at "
    "identical config (different rect-shape order → worse allocator fragmentation), so it hits "
    "exhaustion first, at the epoch tail where fragmentation peaks. The peer then hangs at its next "
    "collective until the watchdog dumps — the 'lagging rank' seen from the other side. Two further "
    "mechanisms stacked on top: (a) in some attempts the rank didn't OOM but stalled >600s in its "
    "train-loop tail under RAM/swap pressure (no collectives enqueued — a dataloader/next() block), "
    "and (b) a separate Ultralytics race where both ranks unlink() the same results.csv at startup "
    "(TOCTOU: exists()→unlink() on both ranks; the loser raises FileNotFoundError and dies before "
    "training even starts — fixed with missing_ok=True in our startup patcher).")
doc.add_paragraph(
    "The permanent fixes, in order of importance: (1) wrap the entire KD loss computation in an "
    "OOM guard — free memory, disable KD, continue on ground-truth loss; a rank must never die from "
    "an auxiliary loss; (2) keep batch/KD-chunk inside the proven memory envelope (16 / chunk 2); "
    "(3) workers=0 in-process loading during the fragile period; (4) 3600s watchdog timeout so a "
    "slow-but-alive rank is not killed prematurely; (5) csv-unlink race patch. With (1)+(2) epoch 1 "
    "completed and checkpointed for the first time; master-evaluated at "
    "P 0.276 · R 0.245 · mAP50 0.152 (a normal epoch-1 baseline).")

doc.add_heading("8. The guardian's own bugs (watching the watcher)", level=1)
doc.add_paragraph(
    "Our 24×7 local-AI guardian caused two of the later incidents, and fixing them mattered as much "
    "as the training fixes: (1) False positives during merge phase — GPUs are legitimately at 0% "
    "while datasets merge, and the dashboard still showed the previous run's frozen batch counter; "
    "the model's chosen action (kill_leftovers) SIGKILLed a healthy starting rank. Fixes: stage-aware "
    "suppression, 20-minute post-restart grace, kill_leftovers removed from the model's allowlist "
    "(executor-internal only), and a global 15-minute mutation cooldown. (2) A probe that counted "
    "dataloader workers as 'main processes' (pgrep matching spawn children too), blinding it to real "
    "rank deaths — fixed by matching only 'python -u worker_launch.py' plus a two-cycle debounce "
    "before RANK_DEAD can fire. Lesson: any autonomous agent needs its own tests; the guardian now "
    "ships with a dry-run mode and every verdict/action is audit-logged.")

doc.add_heading("9. Where things stand now", level=1)
doc.add_paragraph(
    "Student training runs on both RTX 4070s (batch 16, KD guarded, workers=0, spawn method, "
    "persistent loaders where used, in-process validation, local NVMe dataset copies, 3600s "
    "watchdog) with per-epoch validation performed on the master laptop instead: every epoch "
    "checkpoint is snapshot-copied and evaluated there (full P/R/mAP), the best epoch is tracked, "
    "and the overfit guard runs master-side. The guardian supervises with debounce + breakers. "
    "Remaining open threads: re-enabling in-training validation once the epoch-tail stall is fully "
    "characterised (per-rank faulthandler capture is armed for exactly that), upgrading the guardian's "
    "local model when downloads succeed, and the GitHub account cleanup awaiting one browser approval. "
    "The machine-readable evidence trail for all of the above is in docs/ERROR_LOG.md (ERR-01…16).")

_out = "/home/jathnielj/Documents/NIDAR/Model Training/docs/DEBUG_EXPLAINED.docx"
doc.save(_out)
print("saved", _out)
_local = os.path.expanduser("~/Documents/DEBUG_EXPLAINED.docx")
try:
    import shutil as _sh
    _sh.copy2(_out, _local)
    print("mirrored ->", _local)
except Exception as _e:
    print("local mirror skipped:", _e)
