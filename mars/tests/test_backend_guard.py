"""FlagTree mars-backend plugin-convention and guard-behavior tests.

Conditions:
- Subprocess cases re-import triton under controlled environments; they do
  not launch GPU kernels, but run via mars/tests/run_all.sh for consistency.
- Covers the FLAGTREE_BACKEND=mars plugin convention (build-time env ->
  runtime manifestations), the wheel mars-only packaging boundary (nvidia/amd
  co-built into libtriton but not packaged), the USE_HPCC runtime guard
  (knobs.mars.use_hpcc follows HPCC_PATH), and the hpcc-as-cuda-semantics
  compatibility switch TRITON_DISABLE_CUDA_CAMPAT.
"""
import os
import subprocess
import sys

import triton

from common import report, finish, require

PY = sys.executable


def subprocess_check(env_overrides, code):
    env = dict(os.environ)
    env.update(env_overrides)
    proc = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def case_flagtree_backend_convention():
    # FLAGTREE_BACKEND=mars is the build-time plugin convention; its runtime
    # manifestations in an installed wheel: mars backend package + entry point.
    import triton.backends.mars as mars_pkg
    from triton.backends.mars.compiler import HPCCBackend
    from triton.backends.mars.driver import HpccDriver  # noqa: F401
    report("guard_flagtree_backend_convention", True,
           "FLAGTREE_BACKEND=mars convention: triton/backends/mars package + HPCCBackend + "
           "HpccDriver importable; setup.py maps it to TRITON_CODEGEN_BACKENDS + entry point")


def case_wheel_mars_only():
    backends = list(triton.backends.backends)
    pkg_dir = os.path.join(os.path.dirname(triton.__file__), "backends")
    subdirs = sorted(d for d in os.listdir(pkg_dir)
                     if os.path.isdir(os.path.join(pkg_dir, d)) and not d.startswith("__"))
    ok = backends == ["mars"] and subdirs == ["mars"]
    report("guard_wheel_mars_only", ok,
           f"runtime backends={backends}; packaged backend dirs={subdirs} "
           "(nvidia/amd co-built into libtriton, not packaged)")


def case_nvidia_amd_boundary():
    # Honest boundary record: vendor backends are not packaged; selecting one
    # at runtime must fail cleanly (behavior boundary of the mars-only wheel).
    rc, out, err = subprocess_check({}, """
try:
    import triton.backends.nvidia
    print("IMPORT-OK")
except ModuleNotFoundError as e:
    print(f"MODULE-NOT-FOUND: {e}")
""")
    ok = rc == 0 and "MODULE-NOT-FOUND" in out
    report("guard_nvidia_amd_boundary", ok,
           f"import triton.backends.nvidia -> {out or err} (expected: not packaged)")


def case_use_hpcc_guard_true():
    rc, out, err = subprocess_check({"HPCC_PATH": "/opt/hpcc"}, """
from triton import knobs
assert knobs.mars.use_hpcc is True, knobs.mars.use_hpcc
assert knobs.mars.htcc_path and __import__("os").path.exists(knobs.mars.htcc_path)
print("USE-HPCC-TRUE")
""")
    report("guard_use_hpcc_true", rc == 0 and "USE-HPCC-TRUE" in out,
           f"HPCC_PATH=/opt/hpcc -> use_hpcc True, htcc resolved (rc={rc}) {out or err}")


def case_use_hpcc_guard_false():
    # USE_HPCC runtime guard: without a valid HPCC_PATH the mars knobs disable
    # the hpcc toolchain paths (compile would then fail fast, not silently).
    rc, out, err = subprocess_check({"HPCC_PATH": "/nonexistent-hpcc-path"}, """
from triton import knobs
assert knobs.mars.use_hpcc is False, knobs.mars.use_hpcc
assert knobs.mars.htcc_path is None
assert knobs.mars.mlir_opt_path is None
print("USE-HPCC-FALSE")
""")
    report("guard_use_hpcc_guard_false", rc == 0 and "USE-HPCC-FALSE" in out,
           f"HPCC_PATH=/nonexistent -> use_hpcc False, toolchain paths None (rc={rc}) {out or err}")


def case_campat_default():
    # Default: hpcc target is treated with cuda semantics (is_cuda() True).
    rc, out, err = subprocess_check({"TRITON_DISABLE_CUDA_CAMPAT": "0"}, """
from triton.language.target_info import is_cuda, is_hpcc
assert bool(is_cuda()) and bool(is_hpcc())
print("CAMPAT-DEFAULT")
""")
    report("guard_campat_default", rc == 0 and "CAMPAT-DEFAULT" in out,
           f"TRITON_DISABLE_CUDA_CAMPAT=0 -> is_cuda() and is_hpcc() both True (rc={rc}) {out or err}")


def case_campat_fallback():
    # TRITON_DISABLE_CUDA_CAMPAT=1: hpcc no longer masquerades as cuda.
    rc, out, err = subprocess_check({"TRITON_DISABLE_CUDA_CAMPAT": "1"}, """
from triton.language.target_info import is_cuda, is_hpcc, disable_cuda_campat
assert disable_cuda_campat is True
assert bool(is_hpcc()) and not bool(is_cuda())
print("CAMPAT-FALLBACK")
""")
    report("guard_campat_fallback", rc == 0 and "CAMPAT-FALLBACK" in out,
           f"TRITON_DISABLE_CUDA_CAMPAT=1 -> is_cuda() False, is_hpcc() True (rc={rc}) {out or err}")


def case_dist_guard():
    # pyhtshmem / triton_dist not integrated; the distributed dialect import in
    # the mars compiler is guarded (try/except) so core paths stay functional.
    rc, out, err = subprocess_check({}, """
import triton.backends.mars.compiler as c
import triton._C.libtriton as lt
has_dist = hasattr(lt, "distributed")
assert c.enable_dist == has_dist
print(f"enable_dist={c.enable_dist} (libtriton.distributed present: {has_dist})")
""")
    report("guard_dist_not_integrated", rc == 0 and "enable_dist=False" in out,
           f"distributed guarded in compiler.py: {out or err}")


def case_hctle_guard():
    # hctle/TLE not ported in this tree; compiler.py guards the import and the
    # base compile path does not depend on it (known limitation, AGENTS §5).
    rc, out, err = subprocess_check({}, """
import triton.backends.mars.compiler as c
import triton._C.libtriton as lt
has_hctle = hasattr(lt, "hctle")
assert c.enable_hctle == has_hctle
print(f"enable_hctle={c.enable_hctle} (libtriton.hctle present: {has_hctle})")
""")
    report("guard_hctle_not_ported", rc == 0 and "enable_hctle=False" in out,
           f"hctle guarded in compiler.py: {out or err}")


def main():
    case_flagtree_backend_convention()
    case_wheel_mars_only()
    case_nvidia_amd_boundary()
    case_use_hpcc_guard_true()
    case_use_hpcc_guard_false()
    case_campat_default()
    case_campat_fallback()
    case_dist_guard()
    case_hctle_guard()
    sys.exit(finish("test_backend_guard"))


if __name__ == "__main__":
    main()
