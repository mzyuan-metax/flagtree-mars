"""FlagTree mars-backend kernel benchmarks vs SDK-library path (torch device ops).

Conditions:
- Needs a Mars GPU; run via the real machine with HPCC_PATH exported and the
  GPU pinned + idle (see mars/QUICK_START.md). Measurement discipline:
  CUDA_VISIBLE_DEVICES pinned, ht-smi Process section empty before/after,
  each case repeated REPEAT times, best-of reported (shared-card noise guard).

Baseline framing (mars/PERF.md):
- First reference = SDK self-contained library path at equal shape/dtype:
  torch device ops on the Mars stack run through hcPyTorch -> hcBLAS/hcDNN etc.
  (torch.matmul = hcBLAS GEMM path; torch.add/softmax = SDK elementwise paths).
- The SDK wheel set on this machine ships no standalone hcTriton, so there is
  no vendor-Triton cross-reference; the self-built triton-mars wheel is the
  SAME mars codegen lineage (not an independent baseline) and is only noted.
- Baseline is not a ceiling: optimization headroom is assessed in PERF.md.

Usage:
    HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=1 python bench_kernels.py [repeat]
"""
import sys
import time

import torch
import triton
import triton.language as tl

REPEAT = int(sys.argv[1]) if len(sys.argv) > 1 else 3


@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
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
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    tl.store(c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn, acc)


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


def bench(fn, repeat=REPEAT):
    fn()  # warmup (also triggers JIT compile)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return min(times)


def report(name, detail):
    print(f"BENCH {name}: {detail}", flush=True)


def case_vector_add():
    n = 1 << 24  # 16M elements f32
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    grid = (triton.cdiv(n, 1024),)

    t_tri = bench(lambda: add_kernel[grid](x, y, o, n, BLOCK=1024))
    t_torch = bench(lambda: torch.add(x, y, out=o))
    bytes_moved = 3 * n * 4
    report("vector_add_f32_16M",
           f"triton {t_tri*1e3:.3f} ms ({bytes_moved/t_tri/1e9:.1f} GB/s) | "
           f"torch(hcPyTorch) {t_torch*1e3:.3f} ms ({bytes_moved/t_torch/1e9:.1f} GB/s) | "
           f"ratio(torch/triton) {t_torch/t_tri:.2f}x")


def case_matmul(size, dtype):
    M = N = K = size
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = torch.randn(K, N, device="cuda", dtype=dtype)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    flops = 2 * M * N * K

    def tri():
        matmul_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1),
                            b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                            BM=64, BN=64, BK=32)

    t_tri = bench(tri)
    t_torch = bench(lambda: torch.matmul(a, b))
    report(f"matmul_{str(dtype).split('.')[-1]}_{size}",
           f"triton {t_tri*1e3:.3f} ms ({flops/t_tri/1e12:.2f} TFLOPS) | "
           f"torch.matmul(hcBLAS) {t_torch*1e3:.3f} ms ({flops/t_torch/1e12:.2f} TFLOPS) | "
           f"ratio(torch/triton) {t_torch/t_tri:.2f}x")


def case_softmax():
    rows, N = 4096, 1024
    x = torch.randn(rows, N, device="cuda", dtype=torch.float32)
    o = torch.empty_like(x)
    t_tri = bench(lambda: softmax_kernel[(rows,)](x, o, N, BLOCK=1024))
    t_torch = bench(lambda: torch.softmax(x, dim=1))
    bytes_moved = 2 * rows * N * 4
    report("softmax_f32_4096x1024",
           f"triton {t_tri*1e3:.3f} ms ({bytes_moved/t_tri/1e9:.1f} GB/s) | "
           f"torch.softmax(hcPyTorch) {t_torch*1e3:.3f} ms ({bytes_moved/t_torch/1e9:.1f} GB/s) | "
           f"ratio(torch/triton) {t_torch/t_tri:.2f}x")


def main():
    torch.cuda.init()
    print(f"# device: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"# triton {triton.__version__} | torch {torch.__version__} | repeat={REPEAT} (best-of)",
          flush=True)
    case_vector_add()
    case_matmul(1024, torch.float16)
    case_matmul(2048, torch.float16)
    case_matmul(2048, torch.bfloat16)
    case_softmax()
    print("# DONE", flush=True)


if __name__ == "__main__":
    main()
