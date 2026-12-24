# flagtree-mars

[中文版](README_CN.md)

## 1. Overview

FlagTree is a unified compiler for multiple AI chips forked from triton-lang/triton,
providing a Triton-style programming interface and a multi-backend compilation
pipeline. This repository is its Mars HTHPCC (hpcc) source-integrated edition: it
keeps the FlagTree compiler core and interfaces, integrates the first-party `mars`
codegen backend through a `USE_HPCC`-guarded three-way merge, and completes the
adaptation to the hpcc toolchain (`htcc` compiler + MLIR/LLVM), with compilation
and functional verification done on real Mars GPUs.

> Upstream source: [flagos-ai/FlagTree](https://github.com/flagos-ai/FlagTree) (MIT).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 0.5.0 | FlagTree compiler core + `mars` codegen backend three-way-merge integration; realcard functional suite 42/42; tag `v0.5.0` |

> Version line and release identifiers (incl. SDK version) live in [AGENTS.md](AGENTS.md)
> and tags; this section records upstream versions only — no SDK version numbers appear
> anywhere in this README.

## 2. Features

**Supported**:
- FlagTree compiler core + first-party `mars` codegen backend (enabled via
  `FLAGTREE_BACKEND=mars` plugin convention)
- Full JIT compilation chain: ttir → ttgir → MLIR → mlir-opt → LLIR → `htcc` → hcfatbin
- Realcard-verified operator families: elementwise (f32/f16/bf16), block reductions,
  matmul (fp16/bf16 `tl.dot`), row-wise softmax, atomic-add, `tl.trans` inside `tl.dot`,
  math-library mapping (`tl.math` builtins + libdevice externals); deterministic kernels
  bit-exact vs torch eager references
- hpcc runtime driver (HpccDriver over hc_runtime); hpcc target handled with cuda
  semantics (`TRITON_DISABLE_CUDA_CAMPAT=1` fallback switch)
- Public API surface: `triton.jit` / autotune / low-level `triton.compile` (ASTSource +
  GPUTarget) / benchmarking tools (`triton.testing.do_bench`) / fp8e4nv dtype cast

**Not supported / known limitations**:
- `tl.trans`/`tl.permute` standalone store path (ConvertLayout gap outside the dot
  pipeline; trans-inside-dot works) — tracked as KI-FT-01 with an xfail test case
- hctle/TLE not ported (deliberate cut; base compile path does not depend on it)
- pyhtshmem / triton_dist not integrated (deliberate cut; guarded code paths)
- `fp4_to_fp_scaled` merged but not realcard-verified yet (provisional, pending deep dive)
- nvidia/amd backends are co-built into libtriton (dialect linking) but not packaged
  in the wheel (mars-only); proton profiler not built
- mars backend statically linked into `libtriton.so` (not a separate plugin `.so`;
  functionally equivalent)

## 3. Functionality

- Write Triton-style GPU kernels in Python and compile them for Mars GPUs through the
  mars codegen backend
- JIT execution with on-device cache; multi-config autotune with config selection
- Low-level compile API (`ASTSource`/`GPUTarget`) and benchmarking utilities

**Test coverage** (categories this project involves; others not listed):

| Category | Coverage | List |
|---|---|---|
| Operators | 12/15 (80%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function APIs | 23/27 (85.2%) | [api-coverage.md](mars/reports/api-coverage.md) |

> Provisional-unsupported items (1 operator + 2 APIs) are excluded from denominators
> and tracked in the lists. Unsupported items with concrete reasons are itemized in
> each list file; per-item data and method in [AGENTS.md](AGENTS.md).

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify FlagTree (flagtree-mars) on a Mars HTHPCC real machine,
reporting each step and stopping on first failure:
1. Check environment: GPU driver / HTHPCC SDK presence;
2. Get sources: git clone https://github.com/mzyuan-metax/flagtree-mars.git;
3. Build: FLAGTREE_BACKEND=mars with LLVM_SYSPATH set, build the flagtree wheel;
4. Install: pip install the built wheel into an isolated venv;
5. Verify: bash mars/tests/run_all.sh (expect all suites PASS), then run a
   minimal Triton kernel (vector-add) against a torch reference.
```

## 5. Build

```bash
export FLAGTREE_BACKEND=mars TRITON_OFFLINE_BUILD=1 LLVM_SYSPATH=$HOME/mars_llvm
mkdir -p third_party/mars/backend/bin
cp -f $LLVM_SYSPATH/bin/mlir-opt third_party/mars/backend/bin/
python -m pip wheel . --no-deps --no-build-isolation -w dist
```

> Detailed steps, environment and caveats: [mars/QUICK_START.md](mars/QUICK_START.md);
> dependencies: section 8.

## 6. Verify

```bash
bash mars/tests/run_all.sh
# expected tail: SUMMARY test_ops 13/13 PASS / SUMMARY test_api 20/20 PASS /
#                SUMMARY test_backend_guard 9/9 PASS / OVERALL: ALL SUITES PASS
```

> Detailed conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md) and
> [mars/docs/test-suite-usage.md](mars/docs/test-suite-usage.md); itemized lists under
> [mars/reports/](mars/reports/).

## 7. Run (Demo)

```python
import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m)
             + tl.load(y_ptr + offs, mask=m), mask=m)

n = 1 << 20
x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
o = torch.empty_like(x)
add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
torch.cuda.synchronize()
assert torch.equal(o, x + y)
```

> `HPCC_PATH` must be exported before importing torch. No standalone demo cases
> (no `mars/samples/`); more usage in [mars/QUICK_START.md](mars/QUICK_START.md).
> Performance baselines: [mars/PERF.md](mars/PERF.md).

## 8. Requirements

**Hardware**: Mars GPU.

**Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (minimum constraint; exact build
environment in [AGENTS.md](AGENTS.md)); Mars driver prerequisites apply.

**Key dependencies** (exact pins in the dependency file; install via
`mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13.1 (mars-stack hcPyTorch build) | kernel references + device runtime |
| Python | 3.12 | venv for wheel build/test |
| flagtree | this repo's wheel | provides the `triton` module with the mars backend |

Dependency file: [mars/requirements.txt](mars/requirements.txt).

## 9. Release status

Each version is released as a tag (currently `v0.5.0`) with the prebuilt wheel
attached; see the [Releases](../../releases) page.
License & citation: see [LICENSE](LICENSE) (MIT; triton lineage: Copyright 2018-2020
Philippe Tillet / Copyright 2020-2022 OpenAI; FlagTree upstream MIT); please cite
the original work if it helps your research.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
