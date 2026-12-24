"""FlagTree mars-backend public API surface tests.

Conditions:
- Most cases are import-level and do not touch the GPU, but api_jit_warmup
  compiles a kernel through the full mars pipeline (needs GPU + HPCC_PATH);
  run via mars/tests/run_all.sh for the pinned device and queue lock.
- Covers: package version, libtriton mars pybind module, backend discovery
  (plugin convention), knobs.mars (USE_HPCC guard), driver/target,
  HPCCBackend compile stages + options, entry point, JIT warmup, target_info
  cuda-semantics compatibility, libdevice module map, mathlib bitcode,
  optional launch-trace logger.
"""
import importlib
import importlib.metadata
import os
import sys

import torch  # noqa: F401  (import-order guard: HPCC_PATH must precede torch in this stack)
import triton
import triton.language as tl

from common import report, finish, require


def case_version():
    report("api_version", triton.__version__ == "3.6.0",
           f"triton.__version__={triton.__version__} (FlagTree 0.5.0 baseline, triton 3.6.0 lineage)")


def case_libtriton_mars():
    try:
        mars = importlib.import_module("triton._C.libtriton.mars")
        expected = ["passes", "load_dialects", "mlir_opt", "translate_mlir_to_llir",
                    "translate_llvmir_to_hcfatbin", "link_extern_libs"]
        missing = [a for a in expected if not hasattr(mars, a)]
        report("api_libtriton_mars", not missing,
               f"triton._C.libtriton.mars OK; missing attrs: {missing or 'none'}")
    except Exception as e:  # noqa: BLE001
        report("api_libtriton_mars", False, f"import failed: {e}")


def case_backends_list():
    backends = list(triton.backends.backends)
    report("api_backends_list", backends == ["mars"],
           f"triton.backends.backends={backends} (wheel packages mars only)")


def case_knobs_mars():
    from triton import knobs
    htcc_ok = bool(knobs.mars.htcc_path) and os.path.exists(knobs.mars.htcc_path)
    opt_ok = bool(knobs.mars.mlir_opt_path) and os.path.exists(knobs.mars.mlir_opt_path)
    ok = knobs.mars.use_hpcc and htcc_ok and opt_ok
    report("api_knobs_mars", ok,
           f"use_hpcc={knobs.mars.use_hpcc} htcc={knobs.mars.htcc_path} "
           f"mlir_opt={knobs.mars.mlir_opt_path} (exists: htcc={htcc_ok} mlir_opt={opt_ok})")


def case_driver():
    drv = triton.runtime.driver.active
    name = type(drv).__name__
    report("api_driver", name == "HpccDriver", f"active driver={name} ({drv.__module__})")


def case_target():
    t = triton.runtime.driver.active.get_current_target()
    ok = (t.backend == "hpcc" and t.warp_size == 64 and isinstance(t.arch, int))
    report("api_target", ok, f"target={t}")


def case_backend_supports_target():
    from triton.backends.mars.compiler import HPCCBackend
    from triton.backends.compiler import GPUTarget
    hpcc_ok = HPCCBackend.supports_target(GPUTarget("hpcc", 80, 64))
    cuda_not = not HPCCBackend.supports_target(GPUTarget("cuda", 80, 32))
    report("api_backend_supports_target", hpcc_ok and cuda_not,
           f"supports hpcc={hpcc_ok}, rejects cuda={not cuda_not}")


def case_compile_stages():
    from triton.backends.mars.compiler import HPCCBackend
    stages = ["make_ttir", "make_ttgir", "make_mlir", "make_llir", "make_hcfatbin"]
    missing = [s for s in stages if not callable(getattr(HPCCBackend, s, None))]
    report("api_compile_stages", not missing,
           f"ttir->ttgir->mlir->llir->hcfatbin stages; missing: {missing or 'none'}")


def case_options():
    from triton.backends.mars.compiler import HPCCOptions
    import dataclasses
    fields = {f.name for f in dataclasses.fields(HPCCOptions)}
    expected = {"num_warps", "num_stages", "num_ctas", "maxnreg", "pipeline"}
    missing = sorted(expected - fields)
    report("api_options", not missing,
           f"HPCCOptions fields={sorted(fields)[:8]}...; missing: {missing or 'none'}")


def case_entry_point():
    # Check the flagtree distribution's OWN entry points (mars-only packaging).
    # Note: on dev machines a sibling triton-mars dist may be visible through
    # --system-site-packages and contribute extra entry points (amd/nvidia) to
    # a global entry_points() scan; runtime discovery still filters to
    # importable backends (api_backends_list), so check the dist-local file.
    import importlib.metadata as md
    dist = md.distribution("flagtree")
    txt = dist.read_text("entry_points.txt") or ""
    lines = [l.strip() for l in txt.splitlines() if l.strip() and not l.startswith("[")]
    names = {l.split("=")[0].strip() for l in lines}
    report("api_entry_point", names == {"mars"} and "mars = triton.backends.mars" in txt,
           f"flagtree dist entry_points={sorted(names)} (wheel packs mars only)")


def case_jit_warmup():
    @triton.jit
    def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)

    n = 1 << 16
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    kernel = add_kernel.warmup(x, y, o, n, BLOCK=1024, grid=(1,))
    from triton.compiler.compiler import CompiledKernel
    asm_keys = set(getattr(kernel, "asm", {}).keys()) if isinstance(kernel, CompiledKernel) else set()
    ok = isinstance(kernel, CompiledKernel) and "hcfatbin" in asm_keys
    report("api_jit_warmup", ok,
           f"warmup -> {type(kernel).__name__}; asm stages={sorted(asm_keys)}")
    # and actually run the warmed kernel to confirm end-to-end execution
    o.zero_()
    add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    d = (o - (x + y)).abs().max().item()
    report("api_jit_run", d == 0.0, f"post-warmup run max|diff|={d:.3e}")


def case_target_info():
    from triton.language.target_info import is_cuda, is_hpcc, is_hip
    # ConstexprFunction wrappers are directly callable outside JIT
    c = bool(is_cuda())
    h = bool(is_hpcc())
    hip = bool(is_hip())
    report("api_target_info", c and h and not hip,
           f"is_cuda={c} is_hpcc={h} is_hip={hip} (hpcc treated as cuda semantics)")


def case_module_map():
    from triton.backends.mars.compiler import HPCCBackend
    from triton.backends.compiler import GPUTarget
    backend = HPCCBackend(GPUTarget("hpcc", 80, 64))
    mmap = backend.get_module_map()
    mod = mmap.get("triton.language.extra.libdevice")
    ok = mod is not None and hasattr(mod, "exp") and hasattr(mod, "rsqrt")
    report("api_module_map", ok,
           f"libdevice module map -> {getattr(mod, '__name__', None)} (exp/rsqrt present)")


def case_mathlib_bc():
    import triton.backends.mars as mars_pkg
    bc = os.path.join(os.path.dirname(mars_pkg.__file__), "lib", "ext_hpcc_mathlib.bc")
    ok = os.path.exists(bc) and os.path.getsize(bc) > 0
    report("api_mathlib_bc", ok, f"ext_hpcc_mathlib.bc at {bc} (exists={os.path.exists(bc)})")


def case_logger():
    from triton.backends.mars import logger  # noqa: F401
    report("api_logger", True, "triton.backends.mars.logger importable (optional launch trace)")


def case_autotune():
    @triton.autotune(configs=[triton.Config({"BLOCK": 1024}, num_warps=4),
                              triton.Config({"BLOCK": 2048}, num_warps=8)],
                     key=["n"])
    @triton.jit
    def k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) * 2.0, mask=m)

    n = 1 << 16
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    k[(triton.cdiv(n, 1024),)](x, o, n)
    torch.cuda.synchronize()
    d = (o - x * 2).abs().max().item()
    report("api_autotune", d == 0.0, f"multi-config autotune run max|diff|={d:.3e}")


def case_compile_astsource():
    from triton.compiler import ASTSource
    from triton.compiler.compiler import compile as tcompile
    from triton.backends.compiler import GPUTarget

    @triton.jit
    def k(x_ptr, o_ptr, N: tl.constexpr):
        offs = tl.arange(0, N)
        tl.store(o_ptr + offs, tl.load(x_ptr + offs) + 1.0)

    src = ASTSource(fn=k, signature={"x_ptr": "*fp32", "o_ptr": "*fp32"},
                    constexprs={"N": 64})
    kk = tcompile(src, target=GPUTarget("hpcc", 80, 64))
    ok = kk is not None and kk.metadata is not None and "hcfatbin" in getattr(kk, "asm", {})
    report("api_compile_astsource", ok,
           f"triton.compile(ASTSource, GPUTarget hpcc) -> metadata ok, hcfatbin in asm")


def case_do_bench():
    from triton.testing import do_bench
    x = torch.randn(1 << 20, device="cuda", dtype=torch.float32)
    ms = do_bench(lambda: x * 2)
    report("api_do_bench", ms > 0, f"triton.testing.do_bench -> {ms:.3f} ms")


def case_fp8_cast():
    @triton.jit
    def k8(x_ptr, o_ptr, N: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(x_ptr + offs)
        tl.store(o_ptr + offs, x.to(tl.float8e4nv))

    n = 4096
    torch.manual_seed(0)
    x = torch.randn(n, device="cuda", dtype=torch.float32) * 2
    o8 = torch.empty(n, device="cuda", dtype=torch.float8_e4m3fn)
    k8[(1,)](x, o8, N=n)
    torch.cuda.synchronize()
    ref8 = x.to(torch.float8_e4m3fn)
    same = torch.equal(o8.view(torch.uint8), ref8.view(torch.uint8))
    report("api_fp8_cast", same,
           "fp8e4nv cast bitwise-equal to torch cast (conversion path; fp4 path separate, KI-FT-03)")


def main():
    case_version()
    case_libtriton_mars()
    case_backends_list()
    case_knobs_mars()
    case_driver()
    case_target()
    case_backend_supports_target()
    case_compile_stages()
    case_options()
    case_entry_point()
    case_jit_warmup()
    case_target_info()
    case_module_map()
    case_mathlib_bc()
    case_logger()
    case_autotune()
    case_compile_astsource()
    case_do_bench()
    case_fp8_cast()
    sys.exit(finish("test_api"))


if __name__ == "__main__":
    main()
