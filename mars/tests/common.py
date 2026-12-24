"""Shared harness for FlagTree mars-backend functional tests.

Conventions (see mars/tests/run_all.sh and AGENTS.md §6):
- every case prints one line: ``RESULT <name>: PASS|FAIL | <detail>``
- every suite ends with ``SUMMARY <suite> <pass>/<total> PASS``
- process exit code 0 only when all cases passed

Conditions (conditional comments per test-file header):
- test_ops.py / parts of test_api.py need a Mars GPU (CUDA_VISIBLE_DEVICES
  pinned by run_all.sh, queue lock via flock on the shared real machine).
- All suites need the ``flagtree`` wheel installed (triton 3.6.0 line with the
  mars codegen backend) and ``HPCC_PATH`` exported (run_all.sh auto-exports
  /opt/hpcc when present; knobs.mars.use_hpcc gates on it).
"""
import sys

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, bool(ok)))
    print(f"RESULT {name}: {'PASS' if ok else 'FAIL'} | {detail}", flush=True)


def finish(suite_name):
    n_pass = sum(1 for _, ok in RESULTS if ok)
    n_total = len(RESULTS)
    print(f"SUMMARY {suite_name} {n_pass}/{n_total} PASS", flush=True)
    return 0 if n_pass == n_total else 1


def require(condition, message):
    if not condition:
        print(f"FATAL: {message}", file=sys.stderr, flush=True)
        sys.exit(2)
