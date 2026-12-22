#!/usr/bin/env bash
# =============================================================================
# NIDAR all-in-one: GPU-cluster setup checks -> test suite -> training
# =============================================================================
# One command that:
#   1. verifies the environment (python env, GPU, project on every node, config)
#   2. starts the dashboard + GPU agent (optional)
#   3. runs the cluster preflight (packages / ultralytics / driver / routes)
#   4. runs the test suite (syntax, imports, advance_training --dry-run)
#   5. launches 3-node cluster training (or solo) and optionally monitors it
#
# Usage:
#   ~/nidar_all_in_one.sh                 # checks + tests + launch (detached monitor)
#   ~/nidar_all_in_one.sh --plan          # print what would run, change nothing
#   ~/nidar_all_in_one.sh --no-train      # checks + tests only
#   ~/nidar_all_in_one.sh --solo          # single GPU instead of the cluster
#   ~/nidar_all_in_one.sh --detach        # launch and exit (no monitoring)
#   ~/nidar_all_in_one.sh --skip-preflight --skip-dry-run
#
# Epochs / batch sizes are NOT flags on purpose: every rank reads the same values
# from ~/nidar_master_cfg/cluster.env and its rank launcher script, and the run
# aborts on any rank disagreement (config-symmetry check). Edit those files to
# change them, on every node.
# =============================================================================
set -uo pipefail

PROJECT="${NIDAR_PROJECT:-$HOME/Documents/NIDAR/Model Training}"
PY="${PY:-/home/jathnielj/NIDAR/bin/python}"
CFG="$HOME/nidar_master_cfg/cluster.env"
DASH_ENV="$HOME/nidar_master_cfg/dashboard.env"
LAUNCH_CLUSTER="$HOME/nidar_launch_cluster.sh"
LAUNCH_SOLO="$HOME/nidar_launch_solo.sh"
LOG="$PROJECT/output/training.log"

MODE=cluster
DO_TRAIN=1
DO_PREFLIGHT=1
DO_TESTS=1
DO_DRYRUN=1
DO_DASH=1
DETACH=0
PLAN=0
FORCE=0

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31m[x] %s\033[0m\n' "$*" >&2; exit 1; }
run()  { if [ "$PLAN" = 1 ]; then printf '    [plan] %s\n' "$*"; else "$@"; fi; }

usage() {
  awk 'NR > 1 && /^# =====/ {exit} NR > 1 {sub(/^# ?/, ""); print}' "$0"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --plan) PLAN=1 ;;
    --solo) MODE=solo ;;
    --no-train) DO_TRAIN=0 ;;
    --skip-preflight) DO_PREFLIGHT=0 ;;
    --skip-tests) DO_TESTS=0 ;;
    --skip-dry-run) DO_DRYRUN=0 ;;
    --no-dashboard) DO_DASH=0 ;;
    --detach) DETACH=1 ;;
    --force) FORCE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
  shift
done

# ---------------------------------------------------------------- config
[ -f "$CFG" ] && . "$CFG"
MASTER_ADDR="${MASTER_ADDR:-10.42.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
WORKER1_HOST="${WORKER1_HOST:-10.42.0.2}"
WORKER1_USER="${WORKER1_USER:-jathnielj}"
WORKER2_HOST="${WORKER2_HOST:-10.42.1.50}"
WORKER2_USER="${WORKER2_USER:-arco}"
PY_W1="${PY_W1:-/home/jathnielj/NIDAR/bin/python}"
PY_W2="${PY_W2:-/home/newusername/NIDAR/bin/python}"
WORKERS=("${WORKER1_USER}@${WORKER1_HOST}" "${WORKER2_USER}@${WORKER2_HOST}")

CONFIG_SUMMARY="student_epochs=${STUDENT_EPOCHS_OVERRIDE:-default} student_batch=${STUDENT_BATCH_OVERRIDE:-default} teacher_batch=${TEACHER_BATCH_OVERRIDE:-default} kd_chunk=${KD_TEACHER_CHUNK_OVERRIDE:-default} kd_every=${KD_EVERY_OVERRIDE:-default}"

# ---------------------------------------------------------------- 1. setup
log "1/5 environment"
[ -d "$PROJECT" ] || die "project not found: $PROJECT"
[ -x "$PY" ]     || die "python not found: $PY"
command -v nvidia-smi >/dev/null || warn "nvidia-smi not found (CPU-only?)"
echo "  project : $PROJECT ($(readlink -f "$PROJECT"))"
echo "  python  : $PY ($("$PY" -V 2>&1))"
echo "  config  : $CONFIG_SUMMARY"
if [ "$MODE" = cluster ]; then
  echo "  nodes   : master ${MASTER_ADDR} | ${WORKERS[0]} | ${WORKERS[1]}"
  for w in "${WORKERS[@]}"; do
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$w" true 2>/dev/null \
      || die "cannot ssh to $w - fix key auth first"
    ssh -o BatchMode=yes "$w" "test -f '$PROJECT/advance_training.py'" 2>/dev/null \
      || die "shared project missing on $w at '$PROJECT' - mount it (sshfs) first"
    echo "  $w: reachable, shared project visible"
  done
fi

# ---------------------------------------------------------------- 2. services
if [ "$DO_DASH" = 1 ]; then
  log "2/5 dashboard + gpu agent"
  set -a; [ -f "$DASH_ENV" ] && . "$DASH_ENV"; set +a
  if pgrep -f "[t]raining_dashboard.py" >/dev/null; then
    echo "  dashboard already running (port 8766)"
  else
    echo "  starting dashboard on :8766"
    run bash -c "mkdir -p '$PROJECT/output' && setsid nohup '$PY' '$PROJECT/training_dashboard.py' --host 0.0.0.0 --port 8766 >> '$HOME/dashboard.log' 2>&1 < /dev/null &"
  fi
  if pgrep -f "[g]pu_agent.py" >/dev/null; then
    echo "  gpu agent already running (port 8767)"
  else
    echo "  starting gpu agent on :8767"
    run bash -c "setsid nohup '$PY' '$PROJECT/gpu_agent.py' --host 0.0.0.0 --port 8767 >> '$HOME/gpu_agent.log' 2>&1 < /dev/null &"
  fi
else
  log "2/5 dashboard + gpu agent (skipped)"
fi

# ---------------------------------------------------------------- 3. preflight
if [ "$DO_PREFLIGHT" = 1 ] && [ "$MODE" = cluster ]; then
  log "3/5 cluster preflight"
  [ -f "$PROJECT/scripts/preflight_cluster.sh" ] || die "missing $PROJECT/scripts/preflight_cluster.sh"
  if [ "$PLAN" = 1 ]; then
    echo "    [plan] bash $PROJECT/scripts/preflight_cluster.sh"
  else
    pf_out=$(bash "$PROJECT/scripts/preflight_cluster.sh" 2>&1)
    echo "$pf_out" | sed 's/^/  /'
    echo "$pf_out" | grep -q "ALL CHECKS PASSED" || die "preflight failed - fix the mismatches above before launching"
  fi
else
  log "3/5 cluster preflight (skipped)"
fi

# ---------------------------------------------------------------- 4. tests
if [ "$DO_TESTS" = 1 ]; then
  log "4/5 tests"
  if [ "$DO_DRYRUN" = 1 ] && pgrep -f "[w]orker_launch.py --yes" >/dev/null && [ "$FORCE" = 0 ]; then
    warn "training is running - skipping the GPU dry-run (use --force to run it anyway)"
    DO_DRYRUN=0
  fi
  echo "  -- syntax (py_compile)"
  if [ "$PLAN" = 1 ]; then
    echo "    [plan] $PY -m py_compile <project root *.py + scripts/*.py>"
  else
    mapfile -t pyfiles < <(cd "$PROJECT" && ls *.py scripts/*.py 2>/dev/null)
    [ "${#pyfiles[@]}" -gt 0 ] || die "no python files found in $PROJECT"
    (cd "$PROJECT" && "$PY" -m py_compile "${pyfiles[@]}") || die "py_compile failed"
    echo "    OK (${#pyfiles[@]} files)"
  fi

  echo "  -- imports"
  run bash -c "cd '$PROJECT' && '$PY' -c 'import advance_training, cluster_launch, worker_launch; print(\"imports OK\")'" \
    || die "import check failed"

  if [ "$DO_DRYRUN" = 1 ]; then
    echo "  -- advance_training --dry-run (wiring smoke; uses the GPU briefly)"
    run bash -c "cd '$PROJECT' && '$PY' advance_training.py --dry-run --yes" \
      || die "dry-run smoke check failed"
  else
    echo "  -- advance_training --dry-run (skipped)"
  fi
else
  log "4/5 tests (skipped)"
fi

# ---------------------------------------------------------------- 5. training
if [ "$DO_TRAIN" = 0 ]; then
  log "5/5 training (disabled: --no-train)"
  echo "All checks done."
  exit 0
fi

log "5/5 training ($MODE)"
if [ "$PLAN" = 0 ] && pgrep -f "[w]orker_launch.py --yes" >/dev/null && [ "$FORCE" = 0 ]; then
  die "training already running (use --force to stack another run, not recommended)"
fi
if [ "$PLAN" = 0 ] && ss -ltn 2>/dev/null | grep -q ":${MASTER_PORT} " && [ "$MODE" = cluster ]; then
  die "port ${MASTER_PORT} already in use - a rank may already be running"
fi

if [ "$PLAN" = 1 ]; then
  if [ "$MODE" = cluster ]; then
    echo "    [plan] bash $LAUNCH_CLUSTER"
  else
    echo "    [plan] setsid nohup bash $LAUNCH_SOLO"
  fi
  [ "$DETACH" = 1 ] || echo "    [plan] monitor rank 0 until it exits"
  exit 0
fi

if [ "$MODE" = cluster ]; then
  bash "$LAUNCH_CLUSTER" || die "cluster launcher failed"
  MON_PATTERN="[w]orker_launch.py --yes"
else
  setsid nohup bash "$LAUNCH_SOLO" > /dev/null 2>&1 < /dev/null &
  MON_PATTERN="[w]orker_launch.py --yes"
  echo "  solo run started"
fi

[ "$DETACH" = 1 ] && { echo "Detached. Logs: $LOG"; exit 0; }

# ---------------------------------------------------------------- monitor
log "monitoring rank 0 (Ctrl-C stops monitoring, not training)"
pid=""
for _ in $(seq 1 30); do
  pid=$(pgrep -f "$MON_PATTERN" | head -n 1)
  [ -n "$pid" ] && break
  sleep 2
done
[ -n "$pid" ] || die "rank 0 process not found after launch"
echo "  rank 0 pid $pid - updating every 5 min"

status_line() {
  local csv
  csv="$PROJECT/runs_person/yolo11n_person_student_max_range/results.csv"
  if [ -f "$csv" ]; then
    "$PY" - "$csv" <<'PYEOF' 2>/dev/null
import csv, sys
rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(sys.argv[1]))]
if rows:
    r = rows[-1]
    print(f"    epoch {r['epoch']}: mAP50-95={r['metrics/mAP50-95(B)']} mAP50={r['metrics/mAP50(B)']} "
          f"P={r['metrics/precision(B)']} R={r['metrics/recall(B)']}")
PYEOF
  fi
  echo "    gpu: $(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null | head -1)"
}

while kill -0 "$pid" 2>/dev/null; do
  sleep 300
  printf '\n  [%s] still running\n' "$(date '+%H:%M')"
  status_line
done

log "training finished (rank 0 exited)"
status_line
seg_errors=$(
  "$PY" - "$LOG" <<'PYEOF' 2>/dev/null
import sys
from pathlib import Path
text = Path(sys.argv[1]).read_text(errors="replace")
i = text.rfind("===== NIDAR CLUSTER LAUNCH")
seg = text[i:] if i >= 0 else text
for kw in ("CUDA out of memory", "Traceback", "ONLINE KD DISABLED"):
    print(f"    {kw}: {seg.count(kw)}")
PYEOF
)
echo "$seg_errors"
echo "  log: $LOG"
