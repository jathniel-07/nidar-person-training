#!/usr/bin/env python3
"""NIDAR local-AI training guardian — runs 24x7 on the dataset host (master laptop).

Architecture
------------
1. Deterministic telemetry (no LLM): dashboard API + training log/results on the
   master, one-shot SSH probes on both GPU workers (GPU, RAM/swap, process counts,
   sshfs mount health, dmesg OOM count, disk).
2. Rule-based anomaly detection: dead rank, stalled batches, stale log, GPU idle,
   RAM critical, new OOM kills, dead mount.
3. Local LLM diagnosis (Ollama, qwen2.5-coder): on any anomaly (and a 30-min
   heartbeat) the telemetry JSON is sent to the model, which must reply with a
   strict JSON verdict {diagnosis, action, reason, confidence}.
4. Allowlisted executor: the model can only trigger predefined safe actions
   (restart a dead rank, remount sshfs, restart GPU agent/dashboard, notify).
   Circuit breakers cap restart attempts. Everything is audit-logged.
   If the LLM is unreachable, deterministic fallback rules apply the same
   allowlisted fixes for unambiguous failures (dead rank / dead mount).

Safety: no arbitrary shell from the model, no process kills outside exact
training patterns, no data deletion, singleton pidfile, dry-run mode for testing.

Run:  python3 local_ai_guardian.py [--config ~/.config/nidar-guardian/guardian.env] [--dry-run]
Service: scripts/systemd/nidar-guardian.service (user unit, linger-dependent).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE_FILE = HERE / "state.json"
AUDIT_LOG = HERE / "guardian.log"
ALERT_LOG = HERE / "alerts.log"
PID_FILE = HERE / "guardian.pid"

# NOTE: kill_leftovers is deliberately NOT model-selectable - it is executor-internal
# (used only inside restart actions). An earlier live test showed the model choosing
# it against a healthy starting rank during the merge phase (false GPU_IDLE), which
# killed a good run. Mutations are only: restarts, remounts, agent/dashboard restarts.
ALLOWED_ACTIONS = [
    "none", "notify_only",
    "restart_rank0", "restart_rank1", "restart_both",
    "remount_w1", "remount_w2",
    "restart_gpu_agent_w1", "restart_gpu_agent_w2",
    "restart_dashboard",
]
MUTATING_ACTIONS = set(ALLOWED_ACTIONS) - {"none", "notify_only"}

RESTART_ACTIONS = {"restart_rank0", "restart_rank1", "restart_both"}
COOLDOWN_S = 900            # global min seconds between ANY two mutating actions
MAX_RESTARTS_PER_HOUR = 4   # circuit breaker across all restart actions
STALL_CHECKS = 3            # consecutive identical batch readings = stall
HEARTBEAT_S = 1800          # LLM summary cadence when healthy


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def audit(msg, alert=False):
    line = f"[{now_iso()}] {msg}"
    print(line, flush=True)
    try:
        with open(AUDIT_LOG, "a") as f:
            f.write(line + "\n")
        if alert:
            with open(ALERT_LOG, "a") as f:
                f.write(line + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- config
def load_env(path):
    cfg = {}
    p = Path(path).expanduser()
    if p.exists():
        for raw in p.read_text(errors="replace").splitlines():
            raw = raw.strip()
            if raw and not raw.startswith("#") and "=" in raw:
                k, v = raw.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


# ---------------------------------------------------------------- ssh helper
def ssh_run(cfg, host, remote_cmd, timeout=25):
    """Run a command on a worker; direct first, then via worker1 as jump host."""
    user = cfg.get("SSH_USER", "jathnielj")
    pw = cfg.get("SSH_PASSWORD", "")
    env = dict(os.environ)
    if pw:
        env["SSHPASS"] = pw
    base = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8",
            "-o", "BatchMode=no"]
    jhost = cfg.get("WORKER1", "")
    attempts = []
    if pw:
        attempts.append(["sshpass", "-e"] + base + [f"{user}@{host}", remote_cmd])
        if host != jhost and jhost:
            inner = f"sshpass -p {pw!r} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 {user}@{host} {remote_cmd!r}"
            attempts.append(["sshpass", "-e"] + base + [f"{user}@{jhost}", inner])
    else:
        attempts.append(base + [f"{user}@{host}", remote_cmd])
    last_err = ""
    for cmd in attempts:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            if r.returncode == 0:
                return r.stdout
            last_err = (r.stderr or r.stdout).strip()[-300:]
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
    raise RuntimeError(last_err or "ssh failed")


WORKER_PROBE = r"""
echo "UPTIME_P=$(uptime -p 2>/dev/null)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1
free -m | awk 'NR==2{print "RAM_AVAIL_MB="$7} NR==3{print "SWAP_USED_MB="$3}'
echo "MAIN_PROCS=$(pgrep -f 'python -u .*worker_launch[.]py' | wc -l)"
echo "OOM_COUNT=$(echo PASS | sudo -S dmesg 2>/dev/null | grep -ci 'out of memory' || echo 0)"
echo "LOAD=$(uptime | sed 's/.*load average: //')"
df -h ~ | tail -1 | awk '{print "DISK_AVAIL="$4}'
if mountpoint -q "/home/jathnielj/Documents/NIDAR/Model Training" && timeout 6 ls "/home/jathnielj/Documents/NIDAR/Model Training/datasets/distill/train/labels" >/dev/null 2>&1; then echo "MOUNT_OK=1"; else echo "MOUNT_OK=0"; fi
""".strip()


def probe_worker(cfg, host, password):
    cmd = WORKER_PROBE.replace("PASS", password) if password else WORKER_PROBE.replace("echo PASS | sudo -S dmesg", "dmesg")
    out = ssh_run(cfg, host, cmd, timeout=40)
    info = {"reachable": True}
    for line in out.splitlines():
        line = line.strip()
        if "," in line and "MiB" not in line and line[0].isdigit():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                info["gpu_util_pct"] = float(parts[0]); info["gpu_mem_used_mib"] = float(parts[1])
                info["gpu_temp_c"] = float(parts[3]); info["gpu_power_w"] = float(parts[4])
        elif "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    for k in ("RAM_AVAIL_MB", "SWAP_USED_MB", "MAIN_PROCS", "OOM_COUNT"):
        try:
            info[k.lower()] = int(str(info.get(k, "0")).strip().splitlines()[0])
        except (ValueError, IndexError):
            info[k.lower()] = 0
    info["mount_ok"] = str(info.get("MOUNT_OK", "0")) == "1"
    return info


# ---------------------------------------------------------------- master telemetry
def http_json(url, timeout=10, payload=None, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def collect(cfg):
    tel = {"ts": now_iso(), "master": {}, "workers": {}}
    root = Path(cfg.get("PROJECT_DIR", str(HERE.parent))).expanduser()
    # dashboard
    try:
        d = http_json(cfg.get("DASHBOARD_URL", "http://127.0.0.1:8766") + "/api/data", timeout=15)
        p = d.get("progress") or {}
        tel["master"]["progress"] = {k: p.get(k) for k in
                                     ("phase", "label", "percent", "epoch", "total_epochs", "batch", "total_batches", "speed")}
        pl = d.get("pipeline") or {}
        tel["master"]["pipeline_current"] = pl.get("current")
        tel["master"]["distill"] = pl.get("distill")
    except Exception as e:  # noqa: BLE001
        tel["master"]["dashboard_error"] = str(e)[:200]
    # log + results freshness
    logf = root / cfg.get("LOG_REL", "output/training.log")
    if logf.exists():
        st = logf.stat()
        tel["master"]["log_age_s"] = round(time.time() - st.st_mtime, 1)
        tel["master"]["log_size_mb"] = round(st.st_size / 1e6, 1)
    res = root / "runs_person/yolo11n_person_student_max_range/results.csv"
    tres = root / "runs_person/yolo11x_person_teacher_v2/results.csv"
    for name, rp in (("student_results", res), ("teacher_results", tres)):
        if rp.exists():
            tel["master"][name] = {"rows": max(0, len(rp.read_text(errors="replace").strip().splitlines()) - 1),
                                   "age_s": round(time.time() - rp.stat().st_mtime, 1)}
    # workers
    pw = cfg.get("SSH_PASSWORD", "")
    for name, key in (("worker1", "WORKER1"), ("worker2", "WORKER2")):
        host = cfg.get(key, "")
        if not host:
            continue
        try:
            tel["workers"][name] = probe_worker(cfg, host, pw)
        except Exception as e:  # noqa: BLE001
            tel["workers"][name] = {"reachable": False, "error": str(e)[:200]}
    # ollama health
    try:
        v = http_json(cfg.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/version", timeout=5)
        tel["master"]["ollama"] = v.get("version")
    except Exception as e:  # noqa: BLE001
        tel["master"]["ollama_error"] = str(e)[:120]
    return tel


# ---------------------------------------------------------------- detection rules
def detect(tel, hist):
    """Return list of anomalies: [{code, severity, detail}]."""
    out = []
    prog = tel["master"].get("progress") or {}
    phase = prog.get("phase") or ""
    active_phase = phase in ("training", "validating", "labelling", "starting")
    # Pipeline-stage awareness: GPU-idle and batch-stall are MEANINGLESS (and were
    # false positives live) during dataset merge / eval / startup, when GPUs are
    # legitimately at 0% for ~15 min. Only fire them in true training stages.
    stage = tel["master"].get("pipeline_current")
    in_train_stage = stage in ("teacher_train", "student_train", "rect_ft", "distill")
    # Post-restart grace: a relaunch spends ~15 min in merge+eval with 0% GPU and
    # no new batch lines (dashboard still shows the previous run's last batch).
    grace_until = float(hist.get("restart_grace_until", 0) or 0)
    in_grace = time.time() < grace_until
    # dead ranks (only meaningful while a run is supposed to be active).
    # Debounced: a single miscounted probe (ssh truncation, momentary pgrep race
    # during process respawn) must never trigger a restart - require 2
    # consecutive dead readings (~2 min) before RANK_DEAD fires.
    w = tel["workers"]
    mains = {n: info.get("main_procs") for n, info in w.items() if info.get("reachable")}
    if active_phase or tel["master"].get("log_age_s", 9999) < 1800:
        dead_counts = hist.setdefault("rank_dead_counts", {})
        for name, cnt in mains.items():
            if cnt == 0:
                dead_counts[name] = dead_counts.get(name, 0) + 1
                if dead_counts[name] >= 2:
                    out.append({"code": "RANK_DEAD", "severity": "critical",
                                "detail": f"{name} has no worker_launch main process ({dead_counts[name]} consecutive probes)"})
            else:
                dead_counts[name] = 0
    # batch stall: same (epoch,batch) for STALL_CHECKS consecutive healthy polls.
    # Suppressed outside true training stages and during post-restart grace, where
    # the dashboard legitimately replays the previous run's frozen batch counter.
    batch_key = (prog.get("epoch"), prog.get("batch"), prog.get("total_batches"))
    if phase == "training" and batch_key[1] is not None and in_train_stage and not in_grace:
        if hist.get("last_batch_key") == batch_key:
            hist["same_batch_count"] = hist.get("same_batch_count", 0) + 1
        else:
            hist["same_batch_count"] = 0
            hist["last_batch_key"] = batch_key
        if hist["same_batch_count"] >= STALL_CHECKS:
            out.append({"code": "BATCH_STALL", "severity": "high",
                        "detail": f"batch frozen at {batch_key} for {hist['same_batch_count']+1} polls"})
    else:
        hist["same_batch_count"] = 0
        hist["last_batch_key"] = batch_key
    # stale log while dashboard claims activity
    if active_phase and tel["master"].get("log_age_s", 0) > 300:
        out.append({"code": "LOG_STALE", "severity": "high",
                    "detail": f"training.log untouched for {tel['master']['log_age_s']:.0f}s while phase={phase}"})
    # GPU idle on both workers - only in true training stages, never in grace
    utils = [info.get("gpu_util_pct") for info in w.values() if info.get("gpu_util_pct") is not None]
    if active_phase and in_train_stage and not in_grace and len(utils) == 2 and max(utils) < 15:
        out.append({"code": "GPU_IDLE", "severity": "high",
                    "detail": f"both GPUs below 15% util ({utils}) during phase={phase}"})
    # per-worker RAM / mount / new OOM
    prev_oom = hist.get("oom_counts", {})
    new_oom = {}
    for name, info in w.items():
        if not info.get("reachable"):
            out.append({"code": "WORKER_UNREACHABLE", "severity": "critical",
                        "detail": f"{name} ssh probe failed: {info.get('error','?')}"})
            continue
        if info.get("ram_avail_mb") is not None and info["ram_avail_mb"] < 500:
            out.append({"code": "RAM_CRITICAL", "severity": "high",
                        "detail": f"{name} available RAM {info['ram_avail_mb']} MiB (swap used {info.get('swap_used_mb')} MiB)"})
        if not info.get("mount_ok", True):
            out.append({"code": "MOUNT_DEAD", "severity": "critical",
                        "detail": f"{name} sshfs project mount missing or unresponsive"})
        oc = info.get("oom_count")
        if oc is not None:
            new_oom[name] = oc
            if name in prev_oom and oc > prev_oom[name]:
                out.append({"code": "OOM_DETECTED", "severity": "critical",
                            "detail": f"{name} kernel OOM kills increased {prev_oom[name]} -> {oc}"})
    hist["oom_counts"] = new_oom
    return out


# ---------------------------------------------------------------- LLM diagnosis
def consult_llm(cfg, tel, anomalies, heartbeat=False):
    system = (
        "You are the autonomous debugger for a 2-node GPU training cluster (YOLO11 teacher-student, "
        "NCCL DDP on 2x RTX 4070 'worker1'/'worker2', dataset host 'master' via sshfs). "
        "You receive telemetry JSON and detected anomalies. Diagnose the root cause and choose exactly "
        "ONE action from this allowlist: " + ", ".join(ALLOWED_ACTIONS) + ". "
        "restart_rank0/1/both relaunches a dead training rank from its persistent ~/nidar_launch_rankN.sh; "
        "kill_leftovers_* removes orphaned dataloader workers of a dead main; remount_* repairs the sshfs "
        "mount; restart_gpu_agent_* restarts the GPU stats agent; restart_dashboard restarts the master GUI; "
        "notify_only = do not touch the running training. Never choose a restart for a mere stall unless "
        "processes are dead. Respond with ONLY a JSON object: "
        '{"diagnosis": str, "action": str, "reason": str, "confidence": 0..1}'
    )
    user = json.dumps({"telemetry": tel, "anomalies": anomalies,
                       "heartbeat": heartbeat}, default=str)[:9000]
    payload = {
        "model": cfg.get("OLLAMA_MODEL", "qwen2.5-coder:7b"),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False, "keep_alive": "30m",
        "options": {"temperature": 0.1, "num_ctx": 8192},
    }
    r = http_json(cfg.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat",
                  timeout=240, payload=payload)
    content = ((r.get("message") or {}).get("content") or "")
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"LLM gave no JSON: {content[:200]!r}")
    verdict = json.loads(content[start:end + 1])
    if verdict.get("action") not in ALLOWED_ACTIONS:
        raise ValueError(f"LLM action not allowlisted: {verdict.get('action')!r}")
    return verdict


def fallback_action(anomalies):
    codes = {a["code"] for a in anomalies}
    dead = [a["detail"] for a in anomalies if a["code"] == "RANK_DEAD"]
    if any("worker1" in d for d in dead):
        return {"diagnosis": "rank0 main process gone (rule fallback)",
                "action": "restart_both" if any("worker2" in d for d in dead) else "restart_both",
                "reason": "rank0 dead; peer cannot survive alone", "confidence": 0.9}
    if any("worker2" in d for d in dead):
        return {"diagnosis": "rank1 main process gone (rule fallback)", "action": "restart_rank1",
                "reason": "rank1 dead while rank0 store may persist", "confidence": 0.9}
    if any(a["code"] == "MOUNT_DEAD" and "worker1" in a["detail"] for a in anomalies):
        return {"diagnosis": "worker1 sshfs mount dead (rule fallback)", "action": "remount_w1",
                "reason": "mount probe failed", "confidence": 0.9}
    if any(a["code"] == "MOUNT_DEAD" and "worker2" in a["detail"] for a in anomalies):
        return {"diagnosis": "worker2 sshfs mount dead (rule fallback)", "action": "remount_w2",
                "reason": "mount probe failed", "confidence": 0.9}
    return {"diagnosis": "anomaly without unambiguous auto-fix (rule fallback)",
            "action": "notify_only", "reason": "human review required", "confidence": 0.6}


# ---------------------------------------------------------------- executor
def _remote(cfg, worker, cmd, timeout=60):
    host = cfg.get("WORKER1" if worker == "worker1" else "WORKER2", "")
    return ssh_run(cfg, host, cmd, timeout=timeout)


def _kill_leftovers(cfg, worker):
    _remote(cfg, worker,
            "for p in $(pgrep -f '[w]orker_launch'); do kill -9 $p 2>/dev/null; done; "
            "pkill -9 -f 'multiprocessing[.]forkserve[r]' 2>/dev/null; "
            "pkill -9 -f 'multiprocessing[.]spawn[.]main' 2>/dev/null; echo cleaned")


def _launch_rank(cfg, worker):
    script = "~/nidar_launch_rank0.sh" if worker == "worker1" else "~/nidar_launch_rank1.sh"
    return _remote(cfg, worker,
                   f"test -x {script} && setsid -f sh {script} </dev/null >/dev/null 2>&1; "
                   f"sleep 3; pgrep -c -f '[w]orker_launch' || echo 0")


def execute(cfg, action, dry_run=False):
    if dry_run:
        audit(f"[dry-run] WOULD execute: {action}")
        return "dry-run"
    w1, w2 = "worker1", "worker2"
    if action == "kill_leftovers_w1":
        _kill_leftovers(cfg, w1)
    elif action == "kill_leftovers_w2":
        _kill_leftovers(cfg, w2)
    elif action == "restart_rank1":
        _kill_leftovers(cfg, w2); _launch_rank(cfg, w2)
    elif action == "restart_rank0":
        _kill_leftovers(cfg, w1); _kill_leftovers(cfg, w2); _launch_rank(cfg, w1)
        time.sleep(15); _launch_rank(cfg, w2)
    elif action == "restart_both":
        _kill_leftovers(cfg, w1); _kill_leftovers(cfg, w2); _launch_rank(cfg, w1)
        time.sleep(15); _launch_rank(cfg, w2)
    elif action == "remount_w2":
        pw = cfg.get("SSH_PASSWORD", "")
        _remote(cfg, w2, f"echo {pw!r} | sudo -S systemctl restart nidar-mount.service 2>/dev/null; echo done")
    elif action == "remount_w1":
        _remote(cfg, w1, "setsid -f sh ~/nidar_mount.sh </dev/null >/dev/null 2>&1; echo mounting")
    elif action == "restart_gpu_agent_w1":
        _remote(cfg, w1, "pkill -f '[g]pu_agent.py' 2>/dev/null; setsid -f sh ~/nidar_agent.sh </dev/null >/dev/null 2>&1; echo ok")
    elif action == "restart_gpu_agent_w2":
        _remote(cfg, w2, "pkill -f '[g]pu_agent.py' 2>/dev/null; setsid -f sh ~/nidar_agent.sh </dev/null >/dev/null 2>&1; echo ok")
    elif action == "restart_dashboard":
        root = Path(cfg.get("PROJECT_DIR", str(HERE.parent))).expanduser()
        env = dict(os.environ)
        env.update({
            "CLUSTER_NODES": cfg.get("CLUSTER_NODES", "192.168.1.10:master"),
            "CLUSTER_SSH_USER": cfg.get("SSH_USER", "jathnielj"),
            "CLUSTER_SSH_PASSWORD": cfg.get("SSH_PASSWORD", ""),
            "TRAINING_LOG_FILE": str(root / "output" / "training.log"),
        })
        subprocess.run("pkill -f 'training_dashboard.py --host 127.0.0.1 --port 8766' || true",
                       shell=True, timeout=20)
        time.sleep(2)
        subprocess.Popen(
            [sys.executable, "-u", "training_dashboard.py", "--host", "127.0.0.1", "--port", "8766"],
            cwd=str(root), env=env, start_new_session=True,
            stdout=open("/tmp/opencode/dashboard8766.log", "a"), stderr=subprocess.STDOUT)
    elif action in ("none", "notify_only"):
        pass
    else:
        raise ValueError(f"action not implemented: {action}")
    return "done"


def breaker_ok(hist, action):
    now = time.time()
    stamps = [t for t in hist.get("action_stamps", []) if now - t < 3600]
    hist["action_stamps"] = stamps
    if action in RESTART_ACTIONS:
        recent_restarts = hist.get("restart_stamps", [])
        recent_restarts = [t for t in recent_restarts if now - t < 3600]
        hist["restart_stamps"] = recent_restarts
        if len(recent_restarts) >= MAX_RESTARTS_PER_HOUR:
            return False, "restart circuit breaker open (hourly cap)"
    # Global mutation cooldown: ANY mutating action (restart/remount/agent/
    # dashboard) blocks the next one for COOLDOWN_S. Prevents kill<->restart
    # oscillation loops the model fell into during its first live test.
    if action in MUTATING_ACTIONS and now - float(hist.get("last_mutation_at", 0) or 0) < COOLDOWN_S:
        return False, f"global mutation cooldown ({action} too soon after previous mutation)"
    return True, ""


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="~/.config/nidar-guardian/guardian.env")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true", help="single collect+detect cycle (also implies no LLM unless anomaly)")
    args = ap.parse_args()

    # singleton guard
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text().strip())
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if "local_ai_guardian" in cmdline and pid != os.getpid():
                print(f"guardian already running (pid {pid})")
                return 2
        except Exception:
            pass
    PID_FILE.write_text(str(os.getpid()))

    cfg = load_env(args.config)
    cfg.setdefault("PROJECT_DIR", str(HERE.parent))
    interval = int(cfg.get("CHECK_INTERVAL_S", "60"))
    audit(f"guardian started pid={os.getpid()} dry_run={args.dry_run} model={cfg.get('OLLAMA_MODEL','qwen2.5-coder:7b')} "
          f"interval={interval}s workers={cfg.get('WORKER1')},{cfg.get('WORKER2')}")

    hist = {}
    if STATE_FILE.exists():
        try:
            hist = json.loads(STATE_FILE.read_text())
        except Exception:
            hist = {}
    last_heartbeat = 0.0

    while True:
        try:
            tel = collect(cfg)
        except Exception as e:  # noqa: BLE001
            audit(f"collect failed: {e}", alert=True)
            tel = {"master": {}, "workers": {}}
        anomalies = detect(tel, hist)
        prog = tel["master"].get("progress") or {}
        audit(f"cycle phase={prog.get('phase')} epoch={prog.get('epoch')}/{prog.get('total_epochs')} "
              f"batch={prog.get('batch')} anomalies={[a['code'] for a in anomalies]}")
        heartbeat = (time.time() - last_heartbeat > HEARTBEAT_S)
        if anomalies or heartbeat:
            last_heartbeat = time.time()
            verdict = None
            try:
                verdict = consult_llm(cfg, tel, anomalies, heartbeat=heartbeat and not anomalies)
                audit(f"LLM verdict: action={verdict.get('action')} confidence={verdict.get('confidence')} "
                      f"diagnosis={str(verdict.get('diagnosis'))[:220]} reason={str(verdict.get('reason'))[:160]}",
                      alert=bool(anomalies))
            except Exception as e:  # noqa: BLE001
                audit(f"LLM unavailable ({str(e)[:160]}) - rule fallback", alert=bool(anomalies))
                if anomalies:
                    verdict = fallback_action(anomalies)
                    audit(f"fallback verdict: {verdict}", alert=True)
            if verdict and anomalies:
                action = verdict.get("action", "none")
                ok, why = breaker_ok(hist, action)
                if not ok and action in RESTART_ACTIONS:
                    audit(f"breaker blocked {action}: {why} -> notify_only", alert=True)
                    action = "notify_only"
                if action not in ("none", "notify_only"):
                    hist.setdefault("last_action_at", {})[action] = time.time()
                    hist["last_mutation_at"] = time.time()
                    if action in RESTART_ACTIONS:
                        hist.setdefault("restart_stamps", []).append(time.time())
                        # Suppress idle/stall false positives while the relaunched
                        # run spends ~15 min in merge+eval (GPU legitimately 0%).
                        hist["restart_grace_until"] = time.time() + 1200
                    try:
                        res = execute(cfg, action, dry_run=args.dry_run)
                        audit(f"executed {action}: {res}", alert=True)
                    except Exception as e:  # noqa: BLE001
                        audit(f"execute {action} FAILED: {str(e)[:300]}", alert=True)
        try:
            STATE_FILE.write_text(json.dumps(hist, default=str))
        except OSError:
            pass
        if args.once:
            break
        time.sleep(interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
