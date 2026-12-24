"""FlagTree mars-backend operator tests (real Mars GPU required).

Conditions:
- Needs a Mars GPU; run via mars/tests/run_all.sh (pins CUDA_VISIBLE_DEVICES
  and takes the shared-machine flock queue lock). Direct run works too when
  HPCC_PATH is exported and a GPU is free.
- Reference = torch eager on the same device and inputs. Deterministic
  kernels are compared tightly; atomic_add is order-nondeterministic and
  uses a loose tolerance by design.
- Operator families covered (each exercises a distinct lowering path of the
  mars codegen backend):
    elementwise + masked load/store   (TritonMarsGPUToLLVM LoadStore)
    block reduction with loop+mask    (Reduce)
    tl.dot matmul                     (Dot / MMA / pipeline passes)
    row-wise softmax                  (Reduce + math)
    atomic add                        (atomic lowering)
    2D transpose                      (ConvertLayout / shared memory)
    tl.math builtins                  (BuiltinFuncExt -> mathlib)
    libdevice externals               (nv_to_hpcc_map -> ext_hpcc_mathlib.bc)
"""
import sys

import torch
import triton
import triton.language as tl

from common import report, finish, require

require(torch.cuda.is_available(), "no CUDA-visible Mars GPU (run via run_all.sh)")


# ---------------------------------------------------------------- vector-add
@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


def case_vector_add(dtype, atol):
    n = 1 << 20
    torch.manual_seed(42)
    x = torch.randn(n, device="cuda", dtype=dtype)
    y = torch.randn(n, device="cuda", dtype=dtype)
    o = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    d = (o.float() - (x + y).float()).abs().max().item()
    report(f"vector_add_{str(dtype).split('.')[-1]}", d <= atol, f"max|diff|={d:.3e}")


# ---------------------------------------------------------------------- relu
@triton.jit
def relu_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, tl.where(x > 0, x, 0.0), mask=m)


def case_relu():
    n = 1 << 20
    torch.manual_seed(13)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    relu_kernel[(triton.cdiv(n, 1024),)](x, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.relu(x)
    d = (o - ref).abs().max().item()
    report("relu_f32", d == 0.0, f"max|diff|={d:.3e} (expect bit-exact)")


# ------------------------------------------------------------ sum-reduction
@triton.jit
def sum_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, n, BLOCK):
        acc += tl.load(x_ptr + i + offs, mask=i + offs < n, other=0.0)
    tl.store(o_ptr + offs, acc)


def case_sum_reduction():
    n = 1 << 20
    torch.manual_seed(7)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.zeros(1024, device="cuda", dtype=torch.float32)
    sum_kernel[(1,)](x, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    ref = x.view(-1, 1024).sum(0)
    d = (o - ref).abs().max().item()
    rel = d / ref.abs().max().item()
    report("sum_reduction_f32", rel < 1e-5, f"max|diff|={d:.3e} rel={rel:.3e}")


# ---------------------------------------------------------------- max-reduce
@triton.jit
def max_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    for i in range(0, n, BLOCK):
        acc = tl.maximum(acc, tl.load(x_ptr + i + offs, mask=i + offs < n, other=float("-inf")))
    tl.store(o_ptr + offs, acc)


def case_max_reduction():
    n = 1 << 20
    torch.manual_seed(17)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.full((1024,), float("-inf"), device="cuda", dtype=torch.float32)
    max_kernel[(1,)](x, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    ref = x.view(-1, 1024).max(0).values
    d = (o - ref).abs().max().item()
    report("max_reduction_f32", d == 0.0, f"max|diff|={d:.3e} (expect bit-exact)")


# ------------------------------------------------------------------- matmul
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  sam, sak, sbk, sbn, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        k_mask = k * BK + offs_k < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def case_matmul(dtype, atol):
    M = N = K = 512
    torch.manual_seed(3)
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = torch.randn(K, N, device="cuda", dtype=dtype)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    matmul_kernel[grid](a, b, c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        c.stride(0), c.stride(1), BM=64, BN=64, BK=32)
    torch.cuda.synchronize()
    ref = (a.float() @ b.float())
    d = (c - ref).abs().max().item()
    rel = d / ref.abs().max().item()
    report(f"matmul_{str(dtype).split('.')[-1]}", rel < atol, f"max|diff|={d:.3e} rel={rel:.3e}")


# ------------------------------------------------------------------ softmax
@triton.jit
def softmax_kernel(x_ptr, o_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=m, other=float("-inf"))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = tl.sum(e, axis=0)
    tl.store(o_ptr + row * N + offs, e / s, mask=m)


def case_softmax():
    rows, N = 128, 1024
    torch.manual_seed(11)
    x = torch.randn(rows, N, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    softmax_kernel[(rows,)](x, o, N, BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.softmax(x, dim=1)
    d = (o - ref).abs().max().item()
    report("softmax_f32", d < 1e-5, f"max|diff|={d:.3e}")


# ---------------------------------------------------------------- atomic add
@triton.jit
def atomic_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.atomic_add(o_ptr + (offs % 64), v, mask=m)


def case_atomic_add():
    n = 1 << 16
    torch.manual_seed(5)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.zeros(64, device="cuda", dtype=torch.float32)
    atomic_kernel[(triton.cdiv(n, 1024),)](x, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.zeros(64, device="cuda", dtype=torch.float32)
    ref.index_add_(0, torch.arange(n, device="cuda") % 64, x)
    d = (o - ref).abs().max().item()
    report("atomic_add_f32", d < 1e-3, f"max|diff|={d:.3e} (order-nondeterministic, loose tol)")


# ----------------------------------------------------------------- transpose
# Known gap (KI-FT-01, mars/docs/KNOWN-ISSUES.md): the mars codegen backend does
# NOT correctly reorder tl.trans/.T values on the standalone store path —
# values land with their original layout order (reproduced with the canonical
# upstream test_transpose kernel on two independent installs: flagtree wheel
# and triton-mars wheel; same backend lineage). tl.trans INSIDE tl.dot works
# (see test_matmul / diag_transpose_gap.py). This case therefore asserts the
# documented gap state: it PASSes when the gap is confirmed present, and FAILs
# (alerting for re-investigation) if the gap ever disappears -> "转支持" flow.
@triton.jit
def transpose_kernel(x_ptr, o_ptr, M, N, sxm, sxn, som, son,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    x = tl.load(x_ptr + offs_m[:, None] * sxm + offs_n[None, :] * sxn,
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)
    tl.store(o_ptr + offs_n[:, None] * son + offs_m[None, :] * som, tl.trans(x),
             mask=(offs_n[:, None] < N) & (offs_m[None, :] < M))


def case_transpose():
    M, N = 1024, 512
    torch.manual_seed(19)
    x = torch.randn(M, N, device="cuda", dtype=torch.float32)
    o = torch.empty(N, M, device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    transpose_kernel[grid](x, o, M, N, x.stride(0), x.stride(1),
                           o.stride(0), o.stride(1), BM=64, BN=64)
    torch.cuda.synchronize()
    ref = x.t().contiguous()
    d = (o - ref).abs().max().item()
    mismatched = int((o != ref).sum().item())
    if mismatched == 0:
        report("transpose_store_gap_tracking", False,
               "gap DISAPPEARED: tl.trans standalone store now correct — re-investigate, "
               "move to 支持 and update KNOWN-ISSUES KI-FT-01 (转支持 flow)")
    else:
        report("transpose_store_gap_tracking", True,
               f"KI-FT-01 confirmed: max|diff|={d:.3e} mismatched={mismatched}/{o.numel()} "
               "(❌ trans-store unsupported; see mars/docs/KNOWN-ISSUES.md)")


# ------------------------------------------------- tl.math builtins (mathlib)
@triton.jit
def mathlib_builtin_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=1.0)
    e = tl.math.exp(x * 0.001)
    r = tl.math.rsqrt(tl.abs(x) + 1.0)
    s = tl.math.sqrt(tl.abs(x) + 1.0)
    tl.store(o_ptr + offs, e + r + s, mask=m)


def case_mathlib_builtin():
    n = 1 << 16
    torch.manual_seed(23)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    mathlib_builtin_kernel[(triton.cdiv(n, 1024),)](x, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.exp(x * 0.001) + torch.rsqrt(x.abs() + 1.0) + torch.sqrt(x.abs() + 1.0)
    d = (o - ref).abs().max().item()
    rel = d / ref.abs().max().item()
    report("mathlib_builtin_f32", rel < 1e-4, f"max|diff|={d:.3e} rel={rel:.3e}")


# ------------------------------------------- libdevice externals (mathlib.bc)
def case_libdevice_extern():
    from triton.language.extra import libdevice

    @triton.jit
    def libdevice_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=1.0)
        e = libdevice.exp(x * 0.001)
        r = libdevice.rsqrt(tl.abs(x) + 1.0)
        tl.store(o_ptr + offs, e + r, mask=m)

    n = 1 << 16
    torch.manual_seed(29)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    libdevice_kernel[(triton.cdiv(n, 1024),)](x, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    ref = torch.exp(x * 0.001) + torch.rsqrt(x.abs() + 1.0)
    d = (o - ref).abs().max().item()
    rel = d / ref.abs().max().item()
    report("libdevice_extern_f32", rel < 1e-4, f"max|diff|={d:.3e} rel={rel:.3e}")


def main():
    case_vector_add(torch.float32, 1e-5)
    case_vector_add(torch.float16, 1e-2)
    case_vector_add(torch.bfloat16, 3e-2)
    case_relu()
    case_sum_reduction()
    case_max_reduction()
    case_matmul(torch.float16, 1e-2)
    case_matmul(torch.bfloat16, 3e-2)
    case_softmax()
    case_atomic_add()
    case_transpose()
    case_mathlib_builtin()
    case_libdevice_extern()
    sys.exit(finish("test_ops"))


if __name__ == "__main__":
    main()
