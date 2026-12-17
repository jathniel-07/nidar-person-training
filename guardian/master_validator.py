#!/usr/bin/env python3
"""Master-node validation + overfit guard for the student run.

Runs on the dataset-host laptop (idle RTX 5050) while training proceeds on the
two workers with per-epoch validation disabled (ERR-10 workaround):

- watches runs_person/yolo11n_person_student_max_range/snapshots/ for new
  epoch checkpoints (copied by snapshot_watcher.py, or copies last.pt itself
  when run standalone),
- evaluates each NEW snapshot on the merged **val** split at deployment size:
  precision / recall / mAP50 / mAP50-95 (full metrics, not just mAP50-95),
- tracks best epoch by mAP50-95, and applies an overfit guard mirrored from
  the pipeline's in-training guard: with a 4-epoch window, *train loss falling
  while val mAP falls* (val loss is not returned by standalone val; mAP decline
  is the guard signal on master) after epoch >= 30 raises alerts; sustained
  decline >= 8 epochs past peak raises a STOP recommendation in the alert log.
  It never kills training by itself unless MASTER_GUARD_STOP=1 is set in the
  config env (then it touches an empty `stop` file handled by the trainer...
  ultralytics does not poll files, so the stop action is: SIGTERM to the
  worker launchers via the guardian's allowlisted restart path is NOT used;
  instead the guard writes guardian/master_guard_alerts.log and, only if
  MASTER_GUARD_STOP=1, SSH-kills the student mains. Default: alert-only.)

State/logs: guardian/master_eval.log (+ master_guard_alerts.log), best tracking
in guardian/master_guard_state.json. Stdlib + ultralytics/torch via the same
python env used for snapshot evals.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/jathnielj/Documents/NIDAR/Model Training")
RUN = ROOT / "runs_person/yolo11n_person_student_max_range"
SNAP_DIR = RUN / "snapshots"
LAST = RUN / "weights/last.pt"
RESULTS = RUN / "results.csv"
DATA_YAML = ROOT / "datasets/merged/data_merged.yaml"
LOG = ROOT / "guardian/master_eval.log"
ALERTS = ROOT / "guardian/master_guard_alerts.log"
STATE = ROOT / "guardian/master_guard_state.json"
GUARD_DIR = ROOT / "guardian"

WINDOW = 4
MIN_EPOCHS = 30
MAP_MIN_DELTA = 0.0005
STOP_AFTER_DECLINE = 8


def log(msg, alert=False):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")
    if alert:
        with open(ALERTS, "a") as f:
            f.write(line + "\n")


def ckpt_epoch(p):
    code = ("import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False);"
            "print(c.get('epoch','?'))")
    r = subprocess.run([sys.executable, "-c", code, str(p)], capture_output=True, text=True, timeout=180)
    if r.returncode == 0 and r.stdout.strip():
        try:
            return int(r.stdout.strip().splitlines()[-1]) + 1
        except ValueError:
            return None
    return None


def evaluate(p):
    """Full val metrics via advance_training.safe_val on this machine's GPU."""
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import advance_training as at;"
        "from ultralytics import YOLO;"
        "import torch;"
        "m=YOLO(r'%s');"
        "r=at.safe_val(m, at.STUDENT_VAL_BATCH, data=r'%s', split='val', imgsz=at.DEPLOY_IMGSZ,"
        " rect=True, verbose=False, workers=2, **at.precision_kwargs(torch.cuda.is_available()));"
        "print('METRICS', float(r.box.mp), float(r.box.mr), float(r.box.map50), float(r.box.map))"
        % (str(ROOT), str(p), str(DATA_YAML))
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1200, cwd=str(ROOT))
    out = r.stdout.strip().splitlines()
    for line in reversed(out):
        if line.startswith("METRICS"):
            _, p_, r_, m50, m5095 = line.split()
            return {"precision": float(p_), "recall": float(r_), "map50": float(m50), "map5095": float(m5095)}
    raise RuntimeError(f"eval failed rc={r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1][:250]}")


def train_loss_latest(epoch):
    """Sum of train losses for `epoch` (1-based) from results.csv, if present."""
    try:
        lines = RESULTS.read_text(errors="replace").strip().splitlines()
        if len(lines) < 2:
            return None
        hdr = [h.strip() for h in lines[0].split(",")]
        for row in reversed(lines[1:]):
            vals = row.split(",")
            d = dict(zip(hdr, vals))
            if int(float(d.get("epoch", -1))) + 1 == epoch:
                return sum(float(d[k]) for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if k in d)
    except Exception:
        return None
    return None


def guard_update(state, epoch, metrics):
    """Mirror of pipeline overfit guard, adapted: train falling + val mAP falling."""
    tl = train_loss_latest(epoch)
    hist = state.setdefault("hist", [])
    hist.append({"epoch": epoch, "map5095": metrics["map5095"], "map50": metrics["map50"],
                 "precision": metrics["precision"], "recall": metrics["recall"], "train_loss": tl})
    best = state.get("best") or {"map5095": -1, "epoch": None}
    if metrics["map5095"] > best["map5095"] + MAP_MIN_DELTA:
        state["best"] = {"map5095": metrics["map5095"], "epoch": epoch}
        log(f"[MasterGuard] new best mAP50-95 {metrics['map5095']:.4f} at epoch {epoch}")
    verdict = "tracking"
    if epoch >= MIN_EPOCHS and len(hist) >= WINDOW:
        w = hist[-WINDOW:]
        tls = [h["train_loss"] for h in w if h["train_loss"] is not None]
        tr_falling = len(tls) >= 2 and tls[-1] < tls[0]
        map_fell = w[-1]["map5095"] < w[0]["map5095"]
        since_best = epoch - (state["best"]["epoch"] or epoch)
        if tr_falling and map_fell and since_best >= WINDOW:
            verdict = "OVERFIT WARNING"
            log(f"[MasterGuard] OVERFIT WARNING at epoch {epoch}: train loss falling "
                f"({tls[0]:.3f}->{tls[-1]:.3f}), val mAP50-95 {w[0]['map5095']:.4f}->{w[-1]['map5095']:.4f}, "
                f"{since_best} epochs since best (epoch {state['best']['epoch']})", alert=True)
        if since_best >= STOP_AFTER_DECLINE and map_fell:
            verdict = "STOP RECOMMENDED"
            log(f"[MasterGuard] STOP RECOMMENDED: {since_best} epochs since best, mAP still falling. "
                f"Best epoch {state['best']['epoch']} (mAP50-95 {state['best']['map5095']:.4f}) is preserved "
                f"in snapshots/. Human decision advised.", alert=True)
            if os.environ.get("MASTER_GUARD_STOP") == "1":
                log("[MasterGuard] MASTER_GUARD_STOP=1 - stopping student mains via ssh (kill)", alert=True)
                for host in (os.environ.get("WORKER1", "192.168.1.11"), os.environ.get("WORKER2", "192.168.1.12")):
                    subprocess.run(["sshpass", "-p", os.environ.get("SSH_PASSWORD", ""),
                                    "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8",
                                    f"{os.environ.get('SSH_USER','jathnielj')}@{host}",
                                    "for p in $(pgrep -f '[w]orker_launch'); do kill -9 $p 2>/dev/null; done; echo stopped"],
                                   capture_output=True, timeout=60)
    log(f"[MasterGuard] epoch {epoch}: verdict={verdict} best=epoch {state['best']['epoch']} "
        f"mAP50-95={state['best']['map5095']:.4f}")
    return verdict


def main():
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    GUARD_DIR.mkdir(parents=True, exist_ok=True)
    state = {}
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text())
        except Exception:
            state = {}
    evaluated = set(state.get("evaluated", []))
    log(f"master validator started pid={os.getpid()} evaluated_so_far={sorted(evaluated)}")
    while True:
        try:
            # ensure a snapshot exists for the latest checkpoint (standalone mode)
            if LAST.exists():
                ep = ckpt_epoch(LAST)
                if ep:
                    want = SNAP_DIR / f"student_epoch{ep}.pt"
                    if not want.exists():
                        s1 = LAST.stat(); time.sleep(4); s2 = LAST.stat()
                        if (s1.st_size, s1.st_mtime) == (s2.st_size, s2.st_mtime):
                            import shutil
                            shutil.copy2(LAST, want)
                            log(f"snapshot copied {want.name}")
            for snap in sorted(SNAP_DIR.glob("student_epoch*.pt")):
                ep = ckpt_epoch(snap)
                if ep is None or ep in evaluated:
                    continue
                log(f"evaluating {snap.name} (epoch {ep}) on master GPU...")
                m = evaluate(snap)
                log(f"EVAL epoch {ep}: P={m['precision']:.3f} R={m['recall']:.3f} "
                    f"mAP50={m['map50']:.3f} mAP50-95={m['map5095']:.3f}")
                guard_update(state, ep, m)
                evaluated.add(ep)
                state["evaluated"] = sorted(evaluated)
                STATE.write_text(json.dumps(state, indent=1))
        except Exception as e:  # noqa: BLE001
            log(f"master validator error: {e}", alert=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
