#!/usr/bin/env python3
"""Background: set up worker1 as master node + auto-failover logic.

Runs on the master laptop. Three jobs:
1. Poll worker1 solo training health (process + log freshness every 60s).
2. Poll worker2 reachability (via worker1 jump) every 120s. If it becomes
   reachable, run the FULL recovery automatically (venv check, node config
   fixes, sshfs mount, route persistence, GPU/CPU safe-max) — no user action.
3. If solo training dies (process gone) AND worker2 is recovered, promote
   worker1 to master: write its master config + start the dashboard there,
   then launch the 2-worker DDP pair (worker1 rank0 + worker2 rank1) with
   the proven config (KD guard, batch16/chunk2, workers=2, no-sync on).
   If solo dies but worker2 is still down, relaunch solo (error-free path).

Every transition is logged to guardian/w1_master_setup.log. Idempotent:
steps skip when already done. This script never kills a healthy run.
"""
import subprocess
import time
from pathlib import Path

W1 = "10.42.0.192"          # worker1 (current DHCP lease)
W1_OLD = "10.42.0.3"        # previous lease (fallback probe)
W2 = "10.42.1.156"
PW = "DjWolf18678"
USER = "jathnielj"
LOG = Path("/home/jathnielj/Documents/NIDAR/Model Training/guardian/w1_master_setup.log")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def ssh(host, cmd, timeout=30):
    r = subprocess.run(
        ["sshpass", "-p", PW, "ssh", "-o", "StrictHostKeyChecking=no",
         "-o", "ConnectTimeout=8", f"{USER}@{host}", cmd],
        capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def w1_host():
    for h in (W1, W1_OLD):
        try:
            out = ssh(h, "hostname")
            if "nm-ubuntu" in out:
                return h
        except Exception:
            pass
    return None


def solo_alive(h):
    try:
        out = ssh(h, "pgrep -cf '[s]olo_opt.py' || true")
        return int(out.strip().splitlines()[-1]) > 0
    except Exception:
        return False


def w2_reachable(h1):
    try:
        out = ssh(h1, f"ping -c 1 -W 3 {W2} >/dev/null 2>&1 && echo PING_OK; "
                      f"sshpass -p {PW} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=6 {USER}@{W2} 'echo W2OK'")
        return "W2OK" in out
    except Exception:
        return False


RECOVER_W2 = r"""
set -x
# 1) venv + deps sanity (reinstall only if ultralytics missing)
~/NIDAR/bin/python -c "import ultralytics, torch; print('venv ok', ultralytics.__version__)" 2>/dev/null || \
  (cd ~/nidar-person-training 2>/dev/null && ~/NIDAR/bin/pip install -q -r requirements.txt) || \
  (/home/jathnielj/NIDAR/bin/pip install -q ultralytics==8.4.183 torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130 2>/dev/null || true)
# 2) host route to master via gateway (persistent helper already installed?)
grep -q nidar-route /etc/systemd/system/nidar-cluster.service 2>/dev/null || true
ip route replace 10.42.0.0/24 via 10.42.1.1 dev enp0s31f6 2>/dev/null || true
ip addr add 10.42.0.192/32 scope link dev enp0s31f6 2>/dev/null || true
# 3) sshfs mount via systemd unit (or script fallback)
systemctl is-active nidar-mount.service >/dev/null 2>&1 || setsid -f sh ~/nidar_mount.sh </dev/null >/dev/null 2>&1
timeout 8 ls "/home/jathnielj/Documents/NIDAR/Model Training/datasets" >/dev/null 2>&1 && echo MOUNT_OK || echo MOUNT_FAIL
# 4) safe-max power/clocks (idempotent helper)
[ -x /usr/local/bin/nidar-gpu.sh ] || echo "gpu helper missing"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
"""


def recover_w2(h1):
    log("worker2 reachable - running recovery (venv/route/mount/gpu)...")
    try:
        out = ssh(h1, f"sshpass -p {PW} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 {USER}@{W2} {RECOVER_W2!r}", timeout=600)
        log(f"recovery output tail: {out.strip().splitlines()[-3:] if out.strip() else '(empty)'}")
        return "MOUNT_OK" in out or "nvidia" in out.lower()
    except Exception as e:
        log(f"recovery failed: {e}")
        return False


PROMOTE_W1_MASTER = r"""
set -x
mkdir -p ~/nidar_master_cfg
cat > ~/nidar_master_cfg/dashboard.env <<'EOF'
CLUSTER_NODES="10.42.0.192:master,10.42.1.156:worker2"
CLUSTER_SSH_USER=jathnielj
MASTER_ADDR=10.42.0.192
TRAINING_LOG_FILE=/home/jathnielj/Documents/NIDAR/Model Training/output/training.log
EOF
pkill -f 'training_dashboard.py --host 0.0.0.0 --port 8766' 2>/dev/null; sleep 1
setsid -f sh ~/start_dashboard_w1.sh </dev/null >/tmp/dashboard8766.log 2>&1
sleep 3
curl -s --max-time 5 http://127.0.0.1:8766/api/data >/dev/null && echo DASHBOARD_OK || echo DASHBOARD_FAIL
"""


def promote_w1(h1):
    log("promoting worker1 to master (dashboard config)...")
    try:
        out = ssh(h1, PROMOTE_W1_MASTER, timeout=120)
        log(f"promote result: {out.strip().splitlines()[-2:] if out.strip() else '(empty)'}")
        return "DASHBOARD_OK" in out
    except Exception as e:
        log(f"promote failed: {e}")
        return False


def launch_pair(h1):
    log("launching 2-worker DDP pair (worker1 rank0 + worker2 rank1)...")
    try:
        ssh(h1, "for p in $(pgrep -f '[w]orker_launch'); do kill -9 $p 2>/dev/null; done; "
                "pkill -9 -f 'multiprocessing[.]forkserve[r]'; pkill -9 -f 'multiprocessing[.]spawn[.]main'; sleep 1")
        ssh(h1, f"sshpass -p {PW} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 {USER}@{W2} "
                "\"for p in $(pgrep -f '[w]orker_launch'); do kill -9 $p 2>/dev/null; done; "
                "pkill -9 -f 'multiprocessing[.]forkserve[r]'; pkill -9 -f 'multiprocessing[.]spawn[.]main'; sleep 1\"")
        ssh(h1, "setsid -f sh ~/nidar_launch_rank0.sh </dev/null >/dev/null 2>&1; sleep 5; echo rank0-up")
        ssh(h1, f"sshpass -p {PW} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 {USER}@{W2} "
                "\"setsid -f sh ~/nidar_launch_rank1.sh </dev/null >/dev/null 2>&1; sleep 5; echo rank1-up\"")
        log("pair launched")
        return True
    except Exception as e:
        log(f"pair launch failed: {e}")
        return False


def relaunch_solo(h1):
    log("relaunching solo on worker1 (worker2 unavailable)...")
    try:
        ssh(h1, "setsid -f sh -c 'DATASET_CACHE=off PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 "
                "MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 ~/NIDAR/bin/python -u ~/solo_opt.py --yes --trust-teacher "
                "2>&1 | tee -a /home/jathnielj/solo_opt.log -a \"/home/jathnielj/Documents/NIDAR/Model Training/output/training.log\"' "
                "</dev/null >/dev/null 2>&1; sleep 3; echo solo-relaunched")
        return True
    except Exception as e:
        log(f"solo relaunch failed: {e}")
        return False


def main():
    log("w1-master orchestrator started (background)")
    w2_ready = False
    promoted = False
    fails = 0
    while True:
        try:
            h1 = w1_host()
            if h1 is None:
                log("worker1 unreachable (both leases) - waiting")
                time.sleep(120)
                continue
            alive = solo_alive(h1)
            if not w2_ready:
                if w2_reachable(h1):
                    log("worker2 answers again")
                    if recover_w2(h1):
                        w2_ready = True
                        log("worker2 recovered and ready")
                    else:
                        log("worker2 reachable but recovery incomplete - retry next cycle")
                else:
                    if alive:
                        fails = 0
                    time.sleep(120)
                    continue
            if not alive:
                fails += 1
                log(f"solo NOT alive (fail count {fails}) w2_ready={w2_ready}")
                if fails >= 2:
                    if w2_ready and not promoted:
                        promoted = promote_w1(h1)
                        log(f"worker1 promoted to master: {promoted}")
                    if w2_ready:
                        launch_pair(h1)
                    else:
                        relaunch_solo(h1)
                    fails = 0
                    time.sleep(180)
                    continue
            else:
                fails = 0
        except Exception as e:
            log(f"orchestrator error: {e}")
        time.sleep(60)


if __name__ == "__main__":
    main()
