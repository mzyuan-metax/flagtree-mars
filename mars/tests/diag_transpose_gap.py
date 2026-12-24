"""Diagnostic repro for KI-FT-01: tl.trans standalone-store gap on mars backend.

NOT part of run_all.sh (it is an investigation/evidence tool, run manually):

    HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=1 python mars/tests/diag_transpose_gap.py

Findings baked into this script (2026-12-25 realcard, Mars GPU, SDK 3.10.2.6):
- Canonical upstream transpose kernel (python/test/unit/language/test_core.py
  test_transpose pattern: load 2D tile, z = x.T, store Z + off2d.T) FAILS:
  values land with their original layout order (no reordering).
- Same failure on two independent installs sharing the mars codegen backend
  lineage (flagtree wheel; triton-mars wheel) -> backend-lineage gap, not a
  FlagTree merge regression.
- tl.trans INSIDE tl.dot (acc += tl.dot(a, tl.trans(b))) PASSES (rel ~5e-07):
  the MMA/dot operand path handles the transpose correctly.
- Scope: standalone tl.trans/.T (and the tl.permute store family) on the
  TritonMarsGPUToLLVM ConvertLayout/store path. Direction for a future fix:
  inspect ConvertLayout lowering for transposed blocked layouts outside the
  dot pipeline.

The script prints PROBE lines; "GAP-CONFIRMED" means the documented gap state
holds (expected today). If transposes start passing, this flags "GAP-GONE" for
the 转支持 flow (move the item into 支持 and update KNOWN-ISSUES).
"""
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def kernel_upstream(Z, X, SIZE: tl.constexpr):
    # canonical upstream test_transpose pattern
    off = tl.arange(0, SIZE)
    off2d = off[None, :] + (tl.arange(0, 2) * SIZE)[:, None]
    x = tl.load(X + off2d)
    z = x.T
    tl.store(Z + off2d.T, z)


@triton.jit
def kernel_single_tile(X, Z, B: tl.constexpr):
    offs = tl.arange(0, B)
    x = tl.load(X + offs[:, None] * B + offs[None, :])
    tl.store(Z + offs[None, :] * B + offs[:, None], x.T)


@triton.jit
def matmul_bt(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbn, sbk, scm, scn,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        k_mask = k * BK + offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * sam + (k * BK + offs_k)[None, :] * sak,
                    mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptr + offs_n[:, None] * sbn + (k * BK + offs_k)[None, :] * sbk,
                    mask=(offs_n[:, None] < N) & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    tl.store(c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn, acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def probe(name, got, want, exact=True):
    d = (got - want).abs().max().item()
    ok = (d == 0.0) if exact else (d / max(want.abs().max().item(), 1e-30) < 1e-2)
    print(f"PROBE {name}: max|diff|={d:.3e} -> {'OK' if ok else 'MISMATCH'}", flush=True)
    return ok


def main():
    require_gpu = torch.cuda.is_available()
    if not require_gpu:
        print("no CUDA-visible Mars GPU; run on the real machine", file=sys.stderr)
        sys.exit(2)

    SIZE = 128
    x = torch.randn(2, SIZE, device="cuda", dtype=torch.float32)
    z = torch.empty(SIZE, 2, device="cuda", dtype=torch.float32)
    kernel_upstream[(1,)](z, x, SIZE=SIZE)
    torch.cuda.synchronize()
    ok_up = probe("upstream_transpose_single_prog", z, x.t())

    B = 32
    x3 = torch.arange(B * B, device="cuda", dtype=torch.float32).reshape(B, B) + 0.5
    z3 = torch.empty(B, B, device="cuda", dtype=torch.float32)
    kernel_single_tile[(1,)](x3, z3, B=B)
    torch.cuda.synchronize()
    ok_tile = probe("single_tile_trans_store", z3, x3.t())

    M = N = K = 256
    torch.manual_seed(1)
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(N, K, device="cuda", dtype=torch.float16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    matmul_bt[(triton.cdiv(M, 64), triton.cdiv(N, 64))](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=64, BN=64, BK=32)
    torch.cuda.synchronize()
    ok_dot = probe("matmul_trans_in_dot_fp16", c, a.float() @ b.float().t(), exact=False)

    print(f"DIAG tl.trans-in-dot works: {ok_dot}; standalone trans-store works: "
          f"{ok_up and ok_tile}", flush=True)
    if ok_dot and not (ok_up and ok_tile):
        print("GAP-CONFIRMED (KI-FT-01: standalone tl.trans store unsupported)", flush=True)
    elif ok_up and ok_tile and ok_dot:
        print("GAP-GONE (standalone trans-store now correct; run 转支持 flow)", flush=True)
    else:
        print("UNEXPECTED state; investigate manually", flush=True)


if __name__ == "__main__":
    main()
