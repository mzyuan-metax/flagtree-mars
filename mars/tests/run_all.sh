#!/usr/bin/env bash
# FlagTree mars-backend functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh
#
# Conditions / behavior:
# - Auto-exports HPCC_PATH=/opt/hpcc when unset and present (knobs.mars.use_hpcc
#   gates on it) and extends LD_LIBRARY_PATH with the SDK runtime dirs.
# - Pins CUDA_VISIBLE_DEVICES (default GPU1) and, on the shared real machine,
#   takes the GPU queue lock via flock -w $GPU_LOCK_TIMEOUT (default 7200s) on
#   $GPU_LOCK (default ~/.gpu-test.lock). Re-execs itself under the lock.
# - Repo-root self-check: this script lives in <repo>/mars/tests, so the repo
#   root is two levels up; it must contain setup.py and python/triton. A failed
#   self-check exits 4 (guards against wrong relative-depth assumptions).
# - Each suite runs under `timeout $SUITE_TIMEOUT` (default 1800s) and must end
#   with a SUMMARY line; overall exit 0 only if every suite passed.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# ---- repo-root self-check (relative depth guard) ---------------------------
if [ ! -f "$ROOT/setup.py" ] || [ ! -d "$ROOT/python/triton" ]; then
    echo "run_all.sh: repo-root self-check FAILED (expected setup.py + python/triton under $ROOT;" >&2
    echo "            script at $HERE — check the mars/tests relative depth)" >&2
    exit 4
fi

# ---- environment -----------------------------------------------------------
if [ -z "${HPCC_PATH:-}" ] && [ -d /opt/hpcc ]; then
    export HPCC_PATH=/opt/hpcc
fi
if [ -n "${HPCC_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${HPCC_PATH}/lib:${HPCC_PATH}/htgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

PY="${PYTHON:-}"
if [ -z "$PY" ] && [ -n "${FLAGTREE_VENV:-}" ]; then
    PY="$FLAGTREE_VENV/bin/python"
fi
if [ -z "$PY" ]; then
    for c in python3 python; do
        if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
    done
fi
if [ -z "$PY" ]; then
    echo "run_all.sh: no python interpreter found (set PYTHON=... or FLAGTREE_VENV=...)" >&2
    exit 3
fi

# GPU pin: default GPU1 on the shared 2-GPU real machine (GPU0 may serve
# external workloads); override via CUDA_VISIBLE_DEVICES.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

SUITE_TIMEOUT="${SUITE_TIMEOUT:-1800}"
SUITES=(test_ops.py test_api.py test_backend_guard.py)

# ---- GPU queue lock (real machine only; re-exec under flock) ---------------
GPU_LOCK="${GPU_LOCK:-$HOME/.gpu-test.lock}"
if [ "${_FLAGTREE_LOCKED:-0}" != "1" ] && command -v flock >/dev/null 2>&1 \
        && [ -d "$(dirname "$GPU_LOCK")" ]; then
    export _FLAGTREE_LOCKED=1
    exec flock -w "${GPU_LOCK_TIMEOUT:-7200}" "$GPU_LOCK" bash "$0" "$@"
fi

# ---- GPU idle precheck (informational; hard gate is the lock) --------------
if command -v ht-smi >/dev/null 2>&1; then
    echo "== ht-smi (pre-run) =="
    ht-smi 2>/dev/null | tail -8 || true
fi

# ---- run suites ------------------------------------------------------------
declare -a LINEAGES=()
overall=0
for s in "${SUITES[@]}"; do
    echo
    echo "===== $s ====="
    if ! timeout "$SUITE_TIMEOUT" "$PY" "$HERE/$s"; then
        rc=$?
        echo "----- $s: runner-observed failure (rc=$rc)" >&2
        overall=1
    fi
done

echo
echo "===== RUNNER SUMMARY ====="
if [ "$overall" -eq 0 ]; then
    echo "OVERALL: ALL SUITES PASS"
else
    echo "OVERALL: FAIL (see per-suite SUMMARY lines above)"
fi
exit "$overall"
