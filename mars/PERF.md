# PERF — 性能基准与优化台账

> 口径（`mars-hpcc-github` §6A.15）：第一基线 = **SDK 自带库同口径实测**。
> 本机上 torch 设备侧运算经 hcPyTorch 落到 SDK 库路径（`torch.matmul` → hcBLAS GEMM、
> `torch.add`/`torch.softmax` → SDK elementwise 路径），作为同卡同 dtype 同 shape 的对照。
> 本机 SDK wheel 集未附独立 hcTriton，故无「厂商 Triton」独立对照项——自产 triton-mars
> wheel 与 flagtree 同属 mars codegen 血统，**不构成独立基线**，仅备注。
> 测量纪律：钉卡（CUDA_VISIBLE_DEVICES）+ 测前 ht-smi Process 段空 + best-of-3 复跑。
> **基线不是上限**：优化空间评估见下文台账与「优化空间」节。

## 实测基线（2026-12-25，Mars GPU，HPCC SDK 3.10.2.6，torch 2.13.1 mars 线）

脚本：`mars/benchmarks/bench_kernels.py`（best-of-3）；原始数据：
`mars/benchmarks/raw-2026-12-25-run1.log`。

| 用例 | mars 后端 kernel（triton 3.6.0 flagtree） | SDK 库路径对照（torch 设备侧） | 比值 |
|---|---|---|---|
| vector_add f32，16M 元素 | 0.161 ms（1250.6 GB/s） | torch.add 0.151 ms（1333.5 GB/s） | 0.94x |
| matmul fp16 1024³（f32 累加输出） | 0.081 ms（26.67 TFLOPS） | torch.matmul（hcBLAS）0.040 ms（54.33 TFLOPS） | 0.49x |
| matmul fp16 2048³ | 0.801 ms（21.45 TFLOPS） | torch.matmul（hcBLAS）0.128 ms（134.28 TFLOPS） | 0.16x |
| matmul bf16 2048³ | 0.780 ms（22.01 TFLOPS） | torch.matmul（hcBLAS）0.131 ms（131.30 TFLOPS） | 0.17x |
| softmax f32 4096×1024 | 0.069 ms（486.9 GB/s） | torch.softmax 0.047 ms（709.6 GB/s） | 0.69x |

判读：
- **elementwise/softmax 面**：自研 kernel 达 SDK 路径 0.69–0.94x——memory-bound
  算子上 mars codegen 产出已接近库级带宽利用；差距在索引/掩码开销与向量化宽度。
- **GEMM 面**：基准 kernel 为教学式固定 tile（64×64×32、无 autotune、无 pipeline
  选项），2048³ 上 0.16–0.17x 属**预期低配**，不代表 mars 后端 GEMM 能力上限；
  hcBLAS 134 TFLOPS 为 SDK 库基线（fp16，f32 累加）。

## 优化空间评估（基线不是上限）

| 优化项 | 依托平台特性 | 预期收益 | 状态/回退条件 |
|---|---|---|---|
| matmul autotune（tile 128×128/256、num_stages 2–4、num_warps 4–8） | hcTriton autotune（TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS 持久化） | GEMM 面主路径：tile/pipeline 匹配 htcore MMA 分块，预期数倍级 | 待做；回退=固定 tile 基准 |
| pipeline 选项（basic / basic-prefetch / cpasync） | hcTriton pipeline（dot for 循环场景） | 访存延迟隐藏；basic-prefetch 寄存器压力需实测（可能负优化） | 待做；按 shape 实测取舍 |
| GEMM host dispatch 调优（grid layout、per-shape 表） | warp64/htcore MMA 执行模型 | 中小 shape 启动开销摊薄 | 待做 |
| elementwise 向量化加宽（BLOCK/vec 宽度调优） | 内存层次（HBM2e 1.8TB/s 峰值） | vector_add 当前 ~1.25 TB/s，距峰值仍有空间 | 待做 |

结论：当前数值为**功能打通基线**，非优化终点；GEMM 面优化空间明确存在
（autotune + pipeline + dispatch），登记待后续迭代。通用可复用结论（hcTriton
pipeline 在 mars 后端的适用面、autotune 持久化口径）按 §0.10 反哺平台技能。

## 平台特性性能优化台账

| 优化项 | 依托特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （暂无——首版以功能打通为目标，优化台账自下一迭代起登记） | — | — | — | — | — | — |
