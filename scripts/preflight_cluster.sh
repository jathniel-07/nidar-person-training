#!/bin/bash
# Preflight before every cluster relaunch: verify that all three nodes have the
# SAME Python packages (NIDAR env), the SAME NVIDIA driver, and working routes.
# Exits non-zero on any mismatch so a launch can be gated on it:
#     scripts/preflight_cluster.sh && bash ~/nidar_launch_cluster.sh
set -u
MASTER=${MASTER:-10.42.0.1}
W1=${W1:-10.42.0.2}
W2=${W2:-10.42.1.50}
W1_USER=${W1_USER:-jathnielj}
W2_USER=${W2_USER:-arco}
PY_MASTER=${PY_MASTER:-/home/jathnielj/NIDAR/bin/python}
PY_W1=${PY_W1:-/home/jathnielj/NIDAR/bin/python}
PY_W2=${PY_W2:-/home/newusername/NIDAR/bin/python}
TMP=${TMPDIR:-/tmp}/preflight_$$
fail=0

freeze() { "$@" -m pip freeze 2>/dev/null | sort; }

# A locally installed wheel is recorded as `pkg @ file:///path#sha256=<hash>`.
# The temp path differs per node (/tmp/opencode/dl vs /tmp/opencode/dl_w12) even
# when the wheel and its hash are identical, so compare by hash, not by path.
normalize_freeze() {
    sed -E \
        -e 's| @ file://.*#sha256=([0-9a-f]+).*| @ sha256:\1|' \
        -e 's| @ file://.*| @ local-file|' "$1" | sort > "$1.norm"
    mv "$1.norm" "$1"
}

echo "[preflight] collecting package sets..."
freeze "$PY_MASTER" > "$TMP.master"
ssh -o BatchMode=yes "$W1_USER@$W1" "$PY_W1 -m pip freeze 2>/dev/null | sort" > "$TMP.w1"
ssh -o BatchMode=yes "$W2_USER@$W2" "$PY_W2 -m pip freeze 2>/dev/null | sort" > "$TMP.w2"
for f in master w1 w2; do
    normalize_freeze "$TMP.$f"
    echo "  $f: $(wc -l < "$TMP.$f") packages"
done

for node in w1 w2; do
    if diff -q "$TMP.master" "$TMP.$node" > /dev/null; then
        echo "[preflight] OK  packages: master == $node"
    else
        echo "[preflight] FAIL packages: master != $node"
        diff "$TMP.master" "$TMP.$node" | grep -E "^[<>]" | head -20 | sed 's/^</  master:/; s/^>/  '"$node"':/'
        fail=1
    fi
done

# pip freeze only compares version strings. The Ultralytics package can be edited
# in place (cluster patches + earlier debugging), and a drift between ranks changes
# collective sequences at the epoch tail (ERR-10). Hash the whole runtime package.
echo "[preflight] ultralytics runtime file parity..."
ULTRA_ONELINE='import hashlib,pathlib,ultralytics;r=pathlib.Path(ultralytics.__file__).resolve().parent;print("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p.relative_to(r).as_posix()}" for p in sorted(r.rglob("*.py")) if "__pycache__" not in p.parts))'
"$PY_MASTER" -c "$ULTRA_ONELINE" 2>/dev/null | sort > "$TMP.master.ultra"
ssh -o BatchMode=yes "$W1_USER@$W1" "$PY_W1 -c '$ULTRA_ONELINE'" 2>/dev/null | sort > "$TMP.w1.ultra"
ssh -o BatchMode=yes "$W2_USER@$W2" "$PY_W2 -c '$ULTRA_ONELINE'" 2>/dev/null | sort > "$TMP.w2.ultra"
for f in master w1 w2; do
    echo "  $f: $(wc -l < "$TMP.$f.ultra") ultralytics files"
    if [ "$(wc -l < "$TMP.$f.ultra")" -lt 100 ]; then
        echo "[preflight] FAIL could not hash ultralytics on $f (import error?)"
        fail=1
    fi
done
for node in w1 w2; do
    if diff -q "$TMP.master.ultra" "$TMP.$node.ultra" > /dev/null; then
        echo "[preflight] OK  ultralytics files: master == $node"
    else
        echo "[preflight] FAIL ultralytics files differ: master != $node"
        diff "$TMP.master.ultra" "$TMP.$node.ultra" | grep -E "^[<>]" | head -20 | sed 's/^</  master:/; s/^>/  '"$node"':/'
        fail=1
    fi
done

echo "[preflight] export runtime imports (ncnn/pnnx/onnxruntime)..."
for spec in "master:$PY_MASTER" "w1:$PY_W1" "w2:$PY_W2"; do
    node=${spec%%:*}; py=${spec#*:}
    if [ "$node" = master ]; then
        out=$("$py" -c 'import ncnn, pnnx, onnxruntime; print(ncnn.__version__, pnnx.__version__, onnxruntime.__version__)' 2>&1)
    else
        user=$W1_USER; host=$W1
        [ "$node" = w2 ] && user=$W2_USER && host=$W2
        out=$(ssh -o BatchMode=yes "$user@$host" "$py -c 'import ncnn, pnnx, onnxruntime; print(ncnn.__version__, pnnx.__version__, onnxruntime.__version__)'" 2>&1)
    fi
    if [ $? = 0 ]; then
        echo "[preflight] OK  $node: $out"
    else
        echo "[preflight] FAIL $node export runtime: $out"
        fail=1
    fi
done

echo "[preflight] driver versions..."
D_M=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
D_1=$(ssh -o BatchMode=yes "$W1_USER@$W1" 'nvidia-smi --query-gpu=driver_version --format=csv,noheader' 2>/dev/null | head -1)
D_2=$(ssh -o BatchMode=yes "$W2_USER@$W2" 'nvidia-smi --query-gpu=driver_version --format=csv,noheader' 2>/dev/null | head -1)
echo "  master=$D_M w1=$D_1 w2=$D_2"
if [ -n "$D_M" ] && [ "$D_M" = "$D_1" ] && [ "$D_M" = "$D_2" ]; then
    echo "[preflight] OK  driver on all nodes"
else
    echo "[preflight] FAIL driver mismatch (reboot the odd node - see docs/CHANGES_2026-12-20_cluster_sync.md)"
    fail=1
fi

echo "[preflight] connectivity..."
if ssh -o BatchMode=yes "$W1_USER@$W1" "ping -c 1 -W 2 $W2 >/dev/null 2>&1"; then
    echo "[preflight] OK  worker1 -> worker2"
else
    echo "[preflight] FAIL worker1 cannot reach worker2 (missing route? see docs)"
    fail=1
fi
if [ "$fail" = 0 ]; then echo "[preflight] ALL CHECKS PASSED"; else echo "[preflight] MISMATCHES FOUND - fix before launching"; fi
rm -f "$TMP".*
exit "$fail"
