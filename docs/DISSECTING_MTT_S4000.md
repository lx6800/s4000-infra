# 解剖摩尔线程 MTT S4000（`mp_22`）

> **8×摩尔线程 MTT S4000（`mp_22`，单卡 56 MPs / 48 GiB GDDR6 / 整机 384 GiB）微架构实测、多流重叠硬件铁律、vLLM-MUSA 36.2× 性能杀手治理、自研 `mp_22` 推理/MoE/训练融合算子、5.46× 自研 P2P AllReduce、PCIe Gen5 KV 卸载引擎，以及原生 VMM `sleep_mode` 与 MUSA 5.2 IPC 偏移修复。**
>
> 开源代码与全套原始 JSON 数据：[github.com/lx6800/s4000-infra](https://github.com/lx6800/s4000-infra)（Apache-2.0，`pip install -e .` + `bash scripts/verify_all.sh` 一键复现）。

---

## 为什么要写这篇《解剖 MTT S4000》

在国产 GPU 上直接照搬 NVIDIA CUDA 或同厂下一代架构（如 MTT S5000 `mp_31`）的优化套路，往往会精准踩坑：要么去优化没有硬件原生支持的路径（例如 `mp_22` 没有原生 FP8 Tensor Core、且默认 `torch._int_mm` 回退到 0.50 TOPS），要么照搬在另一代架构上有效但在本机完全串行化的多流并发策略。

我们在真实 **8×MTT S4000（`mp_22`）** 节点上坚持**硬件实测驱动（Hardware-First）**：先审计全栈源码与微架构边界，再用真机控制变量实验逐一回答以下 **6 个核心工程问题（Q1–Q6）**：

| 问题 | 核心实测答案 | 对应代码与原始数据 |
|---|---|---|
| **Q1**：MTT S4000（`mp_22`）真实微架构与 8 卡互联画像长什么样？ | **56 MPs**、**24 MB L2（780.52 GB/s）**、**699.89 GB/s GDDR6（91.1%）**、**77.35 TFLOPS BF16**、**3.96× 启动悬崖**、双 PCIe 交换域（同域 `MPB` 45.78 GB/s / 跨主桥 `NODE` 31.36 GB/s）、**PCIe Gen5 55.2/56.2 GB/s**，并捕获 `TF32` 不生效与 `torch._int_mm` 0.50 TOPS 陷阱 | [`phase1_roofline.py`](../benchmarks/phase1_roofline.py), [`phase1_l2_and_int8.py`](../benchmarks/phase1_l2_and_int8.py), [`phase1_comm_and_pcie.py`](../benchmarks/phase1_comm_and_pcie.py) |
| **Q2**：为什么 S4000 多流计算-通信重叠几乎为 0，能否像 S5000 一样靠 SM 互斥破局？ | **PCIe DMA + GEMM 重叠 99.4%–100%**；但 **MCCL + GEMM 仅 1.8%–3.6%**，且实测把计算核压到仅占 **16/56 MPs（留空 40 个 MP）重叠率仍仅 0.5%**——证实 `mp_22` 在调度层串行化计算与 MCCL，唯一真异步并发轴是 **PCIe Gen5 DMA** | [`phase2_overlap.py`](../benchmarks/phase2_overlap.py), [`phase2b_sm_disjoint_overlap.py`](../benchmarks/phase2b_sm_disjoint_overlap.py) |
| **Q3**：生产级 `vllm-musa 0.29.1` 在 S4000 上开箱会踩哪些致命杀手？ | 1）默认 `block_size=16` 使 BS=8 崩塌至 **11.1 tok/s**，切 `block_size=32` 立即恢复 **36.2×（401.9 tok/s）**；2）`TRITON_ATTN` 在 Triton 3.2.0 下编译崩溃；3）2,600 个 16-op MUSA Graph 无驱逐抖动但线性占 **+0.51 MiB/图**，预算 `FULL_DECODE_ONLY` 使 BS=1 再提速 **+16%** | [`phase3_vllm_benchmark.py`](../benchmarks/phase3_vllm_benchmark.py), [`phase3_deep_graph_cap.py`](../benchmarks/phase3_deep_graph_cap.py) |
| **Q4**：MUPTI 剖面驱动下，手写 `-fno-fast-math` `mp_22` 融合核与热钩子收益如何？ | 未融合 Transformer MLP 块中胶水算子占 **84.4%** GPU 时间；手写 6 个原生 `mp_22` 核覆盖推理/W8A8/MoE/训练，实现 **1.24×–4.58×** 加速与严格精度对齐，并通过 `S4000_OPT_ENABLE=1` 零侵入挂入 vLLM 验证 100% 贪心输出一致 | [`phase4_fused_kernel_audit.py`](../benchmarks/phase4_fused_kernel_audit.py), [`phase4b_moe_int8_audit.py`](../benchmarks/phase4b_moe_int8_audit.py), [`phase4c_vllm_live_hook_ab.py`](../benchmarks/phase4c_vllm_live_hook_ab.py) |
| **Q5**：能否用纯自研引擎补齐 S4000 两大短板（PCIe AllReduce 慢 + KV 离散卸载塌陷）？ | **自研 P2P AllReduce 碾压 MCCL**：2 卡 **5.46×（38.0 GB/s）**、4 卡 **4.65×（24.7 GB/s）**、8 卡 **3.83×（8.5 GB/s）**；**`musa_kvcacheio`** 在 48 层 64K 上下文提速 **27.20×（41.2 GB/s）**，5 卡全双工 100/100 零字节差异 | [`phase5c_p2p_car_vs_mccl.py`](../benchmarks/phase5c_p2p_car_vs_mccl.py), [`bench_kvcacheio.py`](../benchmarks/bench_kvcacheio.py), [`phase5b_vllm_kv_offload_e2e.py`](../benchmarks/phase5b_vllm_kv_offload_e2e.py) |
| **Q6**：原生 VMM RL `sleep_mode` 与 MUSA 5.2 跨进程 IPC 陷阱在 S4000 上是否同样存在？ | **VMM 原生支持**：16 GiB **7.41 ms** 休眠释放 15.90 GiB、**28.99 ms** 唤醒清零、**0 计算图重捕获**；**IPC 子切片偏移丢失陷阱真机复现**（raw IPC 读错 `+4 MiB` 基址），用 `muMemGetAddressRange_v2` 100% 修复 | [`bench_vmm_and_ipc.py`](../benchmarks/bench_vmm_and_ipc.py), `s4000-opt doctor / profile` |

---

## 实验环境基线

- **硬件**：8 × MTT S4000（`mp_22`，56 MPs，单卡 48 GiB / 49,049 MiB GDDR6，整机 384 GiB，PCIe Gen5 x16），128 vCPU Intel Xeon Gold 6430，1.0 TiB RAM，400 GiB `/dev/shm`
- **拓扑**：GPU 0–3 同交换域（`MPB`）、GPU 4–7 同交换域（`MPB`），跨组走主桥（`NODE`），无 MTLink；`musaDeviceCanAccessPeer` 实测 **56/56 有向 GPU 对全开 P2P**
- **软件栈**：Ubuntu 22.04.5 LTS，Driver `5.2.0-server` / `mthreads-gmi 2.4.2` / MUSA Toolkit `5.2.0`（`mcc 5.2.0`, `libmccl 2.11.4`, `libmudnn 3.4.0.0`, `libmublas 1.13.0`, `libmupti 1.3.0`），Python `3.10.12`，`torch 2.11.0.post1`，`torch_musa 2.11.0.post1+b431668`，`vllm 0.29.1.dev0.musa`，`triton 3.2.0`

---

## Q1：MTT S4000（`mp_22`）微架构与 8 卡互联真实画像

### 1.1 精确 24 MB L2 缓存拐点与 GDDR6 带宽
通过在 MUSA Graph 内批处理拷贝（消除单次 launch 抖动），从 64 KB 扫到 512 MB 工作集，清晰定位出 `mp_22` 的存储层次：
- **L2 峰值带宽**：工作集 `16 MB → 24 MB` 达到 **775.72 → 780.52 GB/s**；
- **L2 溢出悬崖**：工作集刚过 24 MB 到 **32 MB**，带宽立刻跌落至 **555.57 GB/s**（实锤 `mp_22` L2 容量约 **24 MB**，对照 S5000 `mp_31` 的 60 MB）；
- **GDDR6 持续带宽**：大工作集（512 MB–1 GB）稳定在 **696.36–699.89 GB/s**，达标称 768 GB/s 的 **91.1%**。

### 1.2 计算 Roofline、M 维度带宽平台与两个低精度陷阱
8192³ 方阵 GEMM 峰值算力：
- **BF16**：**77.35 TFLOPS**（FP16 **76.80 TFLOPS**）
- **FP32**：**16.14 TFLOPS**
- **陷阱 A（TF32 无效）**：开启 `torch.backends.mudnn.allow_tf32=True` + `set_float32_matmul_precision("high")` 后仍为 **15.90 TFLOPS**，并未走 Tensor Core。
- **陷阱 B（`torch._int_mm` 标量回退）**：在 `mp_22` 上 `torch._int_mm` 8192³ 耗时 2,202 ms，仅 **0.50 TOPS**（比 BF16 慢 150×），S4000 W8A8 推理必须走 TileLang / muBLAS 算子而非 `torch._int_mm`。
- **LLM Linear M-Sweep（`5120×5120` BF16）**：`M=1/2` 有效带宽 299–335 GB/s；但 **`M=4..128` 整个 Decode 批量区间延迟死锁在 ~0.215 ms（有效带宽仅 ~245 GB/s，约 35% GDDR6 峰值）**，直到 **`M ≈ 256`** 才跨过 Ridge Point（53.9 TFLOPS）。

### 1.3 Kernel 启动悬崖与 8×8 PCIe 拓扑不对称
- **启动悬崖**：500 个极小 Decode 算子链在 Eager 下耗 **16.50 µs/op**，捕获 MUSA Graph 后降至 **4.20 µs/op（3.96× 加速）**。
- **8×8 P2P 矩阵（64 MB）**：同交换域 `MPB`（`0–3` 或 `4–7`）均值 **45.78 GB/s**，跨主桥 `NODE`（`0–3 ↔ 4–7`）**31.36 GB/s**（**1.46× 不对称**，因此 TP=4 务必绑在同一交换域）。
- **PCIe Gen5 x16 连续 DMA**：Pinned H2D **55.18 GB/s** / D2H **56.21 GB/s**。

---

## Q2：S4000 多流计算-通信重叠的硬件铁律

对照 S5000（`mp_31` 上靠 SM 互斥切分 16+40 SM 可实现 +87.4% 重叠），我们在 S4000（`mp_22`）上做了三组控制变量实测：

| 并发组合 | 单跑计算 | 单跑通信/DMA | 多流并发耗时 | 实测重叠率 | 硬件结论 |
|---|---:|---:|---:|---:|---|
| **PCIe H2D 128MB + 4096³ BF16 GEMM** | 35.98 ms | 34.76 ms | **35.11 ms** | **~100%** | 拷贝引擎与 56 MPs 物理隔离 |
| **PCIe D2H 128MB + 4096³ BF16 GEMM** | 35.98 ms | 35.88 ms | **36.20 ms** | **99.4%** | 异步 KV 卸载几乎零 compute 干扰 |
| **4 卡 MCCL 16/64MB + BF16 GEMM** | 35.5 ms | 32.2 / 122.7 ms | 66.5 / 157.6 ms | **2.2%–3.6%** | 默认几乎完全串行 |
| **8 卡 MCCL 16/64MB + BF16 GEMM** | 35.8 ms | 51.6 / 201.1 ms | 86.6 / 236.2 ms | **1.8%–2.5%** | 默认几乎完全串行 |
| **SM 互斥验证：仅占 16/56 MPs（留空 40 MP）+ 4 卡 MCCL** | 50.83 ms | 37.01 ms | **87.66 ms** | **0.5%** | **`mp_22` 硬件调度层串行化计算与 MCCL** |

> **关键工程铁律**：在 MTT S4000（`mp_22`）上不要浪费时间强行移植 S5000/CUDA 的计算-MCCL 多流重叠，因为即使留空 40 个 MP 且零 L2 争用，硬件调度器仍会串行化两条计算/集合通信流；S4000 上唯一真正 100% 并发的异步轴是 **PCIe Gen5 DMA + 计算**（异步 KV 卸载/预取）。

---

## Q3：生产级 `vllm-musa` 杀手治理与真实模型实测

在真实模型上跑 `vllm 0.29.1.dev0.musa` 时，我们踩中并定位了 3 个核心问题：
1. **默认 `block_size=16` 导致 36.2× 吞吐崩塌**：在 `Qwen3-1.7B`（BF16，TP=1，`FLASH_ATTN`）上，不传 `--block-size=32` 会导致引擎初始化飙至 56.6s、BS=8 崩塌至 **11.1 tok/s**；显式传入 **`block_size=32` + `VLLM_USE_DEEP_GEMM_E8M0=0`** 后初始化骤降 **5.2×（10.8s）**，BS=8 恢复至 **401.9 tok/s（36.2×）**！
2. **`TRITON_ATTN` 编译崩溃**：`triton_unified_attention.py:86` 的 `int | None` 注解在 `triton 3.2.0` 下抛出 `TypeError`，必须锁定 `FLASH_ATTN + block_size=32`。
3. **MUSA Graph 句柄上限与线性显存成本**：Driver 5.2.0 在 `mp_22` 上压测至 **2,600 个 16-op 多算子图未触发 LRU 驱逐抖动**（最新/最旧 48 图回放均稳在 `11.35–11.44 ms`），但呈严格线性显存成本 **+0.51 MiB/图**（2,600 图占 +1.53 GiB/卡）；用 `FULL_DECODE_ONLY` 紧凑几何分桶 `[1,2,4,8,16,32,64]` 即可兼顾低显存与 BS=1 **+16.0%** 延迟收益。

### 3.1 真机端到端 Serving 吞吐：`Qwen3-1.7B`（28L）与 `Qwen3-8B`（36L）BF16

| 模型 & 配置（`FLASH_ATTN`, `output_len=64`） | Init | BS=1 Out | BS=8 Out | BS=32 Out | BS=64 Out / Total |
|---|---:|---:|---:|---:|---:|
| `Qwen3-1.7B` TP=1 Eager（**默认 `block_size=16` 坑**） | 56.6 s | 9.8 tok/s | **11.1 tok/s** | — | — |
| `Qwen3-1.7B` TP=1 Eager（`block_size=32`） | **10.8 s** | 59.2 tok/s | **401.9 tok/s (36.2×)** | 1,080.9 tok/s | 1,539.7 / 3,704.9 tok/s |
| `Qwen3-1.7B` TP=1 Graph Budgeted（`FULL_DECODE_ONLY`） | 81.3 s | **68.7 tok/s (+16%)** | 397.3 tok/s | 1,045.8 tok/s | 1,476.3 / 3,552.4 tok/s |
| `Qwen3-1.7B` TP=4 同交换域 `MPB`（GPUs 4–7） | 93.5 s | 61.2 tok/s | 408.9 tok/s | 1,395.0 tok/s | 2,182.9 / 5,252.7 tok/s |
| **`Qwen3-1.7B` TP=8 整机 8×S4000（GPUs 0–7）** | 94.2 s | 63.5 tok/s | 400.4 tok/s | 1,392.3 tok/s | **2,252.9 / 5,420.9 tok/s** |
| `Qwen3-8B`（36L）TP=1 Eager（`block_size=32`） | 42.8 s | 28.4 tok/s | 162.3 tok/s | 450.3 tok/s | 628.6 / 1,512.6 tok/s |
| `Qwen3-8B`（36L）TP=1 Graph Budgeted | 93.1 s | 28.8 tok/s | 163.8 tok/s | 455.6 tok/s | 623.0 / 1,499.0 tok/s |
| `Qwen3-8B`（36L）TP=2 同交换域 `MPB`（GPUs 4–5） | 103.0 s | **39.3 tok/s (+36.5%)** | 231.4 tok/s | 689.2 tok/s | 991.1 / 2,384.9 tok/s |
| **`Qwen3-8B`（36L）TP=4 同交换域 `MPB`（GPUs 4–7）** | 101.9 s | 38.9 tok/s | **253.9 tok/s (+55%)** | **782.5 tok/s (+72%)** | **1,148.3 / 2,763.0 tok/s (+84.3%)** |

> 观察到 `Qwen3-8B` 在同交换域内从 TP=1 扩到 TP=2/TP=4 时，BS=64 吞吐随卡数获得 **+59.1% / +84.3%** 的显著扩展；而在 BS=1 下受限于 36 层 × 2 次 MCCL AllReduce（每次 112 µs），进一步印证了 Q5 自研 P2P AllReduce（把 16–64 KB 延迟压低 **4.65×** 至 23.5 µs）对小批低延迟服务的巨大空间。

---

## Q4：MUPTI 剖面驱动的 `mp_22` 融合算子与零侵入热钩子

`s4000-opt profile`（PrivateUse1 / MUPTI）对标准 `5120 → 13824` Transformer MLP + RMSNorm 块剖析显示：两次 BF16 GEMM 仅占 **15.6%** GPU 时间，其余 **84.4%** 消耗在 12 个分散的 `muDNN` 胶水算子上。

我们关闭 `-ffast-math`（`mcc --offload-arch=mp_22 -O3 -fno-fast-math`），用纯 `extern "C"` ABI 手写了 6 套 `mp_22` 原生算子（覆盖推理、W8A8 INT8、MoE 路由与多模态/LLM 训练）：
- **`fused_add_rmsnorm`**（BF16/FP16）：**3.03×–3.06×** 加速，残差更新 100% 逐比特一致；
- **`fused_add_rmsnorm_int8`**（BF16→INT8 动态量化）：**3.47×–4.52×** 加速，`scale` 相对误差 ≤ `2.5e-7`；
- **掩码安全 `fused_topk_softmax`**（`E=64/128, K=6/8`）：**1.30×–1.60×** 加速，`id_exact=True`，`-inf/NaN` 压测 **0/64 重复专家 ID**；
- **`fused_silu_and_mul`**（BF16/FP16）：**1.24×** 加速，全量 65,536 有限位模式 **0 NaN**；
- **训练算子 `fused_swiglu_bwd`（BF16）**：**3.39×–4.58×** 加速（`T=4096, D=13824` 达 4.58×）；
- **训练算子 `fused_vision_rope_3d`（BF16 前反向）**：实测对比了带 `int64` 除法的初版（大 N 下退化至 0.54×）与零除法 2D Grid 终版（彻底消除非 2 次幂 `int64` 除法瓶颈）。

### 4.1 `mp_22` 除法优化案例（3D Vision RoPE：`0.54× → 5.28×`）与 Live vLLM 钩子诚实审计

| 算子 / 实验 | 形状与精度 | Eager / 对照 | `mp_22` 实测 | 加速比 / 结论 |
|---|---|---:|---:|---|
| `3D-RoPE` 初版（1D Grid 含 `int64` 除法） | `N=16384, H=16, D=80` BF16 | 1,884.7 µs | 3,465.8 µs | **0.54×（反慢，非 2 次幂 `int64` 除法陷阱）** |
| **`3D-RoPE` 终版（2D Grid 零除法直映）** | `N=4096, H=16, D=128` BF16 | 993.7 / 994.9 µs | **188.7 / 188.5 µs** | **Fwd 5.27× / Bwd 5.28×（较初版提速 ~10×）** |
| **`3D-RoPE` 终版（2D Grid 零除法直映）** | `N=16384, H=32, D=128` BF16 | 6,308.2 / 6,304.9 µs | **1,234.4 / 1,235.2 µs** | **Fwd 5.11× / Bwd 5.10×** |
| Live vLLM `RMSNorm` Python `ctypes` 钩子 A/B | `Qwen3-1.7B` 实机 16,856 次拦截 | BS=1 59.8 / BS=64 1,742.4 tok/s | 53.0 / 1,732.5 tok/s | `-11.4% / -0.6%`（`vllm_c` 已有 C++ 算子，Python `ctypes` 调度反增开销；默认关闭，聚焦缺失算子） |

---

## Q5：用自研双引擎突破 S4000 两大系统短板

### 5.1 自研 `mp_22` P2P Custom AllReduce（最高 **5.46×** 超越 MCCL）
本机实测 MCCL AllReduce 在纯 PCIe 上仅跑出 6.2–8.3 GB/s（即使调 `MCCL_P2P_LEVEL=SYS` / `MCCL_SHM_DISABLE=1` 也纹丝不动），而两两 P2P 实测高达 45.8 GB/s。我们手写 `s4000_p2p_allreduce.mu`（1-Shot 向量化直读 + 2-Shot P2P Reduce-Scatter/AllGather，全卡 `max_err = 0.0`）：

| 规模 | 典型尺寸 | MCCL AllReduce | 自研 P2P AllReduce（自动路由） | 加速比 |
|---|---|---:|---:|---:|
| **2 卡 `MPB` (`4,5`)** | 256 KB | 103.5 µs (2.53 GB/s) | **18.9 µs (13.83 GB/s)** (`1shot`) | **5.46×** |
| **2 卡 `MPB` (`4,5`)** | 64 MB | 8,224.1 µs (8.16 GB/s) | **1,764.9 µs (38.02 GB/s)** (`1shot`) | **4.66×** |
| **4 卡 `MPB` (`4..7`)** | 16 KB (Decode) | 109.4 µs (0.22 GB/s) | **23.5 µs (1.05 GB/s)** (`1shot`) | **4.65×** |
| **4 卡 `MPB` (`4..7`)** | 64 MB (Prefill) | 12,179.9 µs (8.26 GB/s) | **4,082.0 µs (24.66 GB/s)** (`2shot_kern`) | **2.98×** |
| **8 卡整机 (`0..7`)** | 16 KB (Decode) | 148.5 µs (0.19 GB/s) | **38.8 µs (0.74 GB/s)** (`1shot`) | **3.83×** |
| **8 卡整机 (`0..7`)** | 64 MB (Prefill) | 20,026.3 µs (5.86 GB/s) | **13,861.1 µs (8.47 GB/s)** (`2shot_kern`) | **1.44×** |

### 5.2 PCIe Gen5 KV 卸载引擎 `musa_kvcacheio`（最高 **27.20×**，5 卡全双工 0 错）
利用 Q2 证实的 **PCIe DMA + Compute ~100% 重叠** 铁律，我们用 GPU `uint4` Gather/Scatter 缓冲池 + 单次连续 PCIe Gen5 DMA + 按卡 RAII `MusaDeviceGuard` 构建了 `musa_kvcacheio`：
- **5 卡并发全双工压测（GPUs `0,4,5,6,7`）**：**100/100 并发传输，0 字节差异**；
- **48 层 MoE（TP=8 单卡 16 KB/页）64K 上下文（1,536 MB KV）**：Stock `1,069.5 ms` → **`39.8 ms`（H2D 26.85× / D2H 27.20×，41.2 GB/s）**！

### 5.3 真机 vLLM `FLASH_ATTN` 冷预填充 vs `musa_kvcacheio` 前缀召回 TTFT（`Qwen3-1.7B` BF16）

| 前缀长度 | 冷预填充 TTFT（vLLM `FLASH_ATTN`） | Stock 逐页 CPU 召回 | **`musa_kvcacheio` 召回** | **TTFT 总加速（vs 冷预填充）** | **召回加速（vs Stock）** |
|---:|---:|---:|---:|---:|---:|
| **4,096** | 378.23 ms | 29.64 ms | **13.18 ms** | **28.70×** | 2.25× |
| **8,192** | 967.78 ms | 59.84 ms | **23.54 ms** | **41.11×** | 2.54× |
| **16,384** | 2,856.69 ms | 120.41 ms | **43.60 ms** | **65.52×** | 2.76× |

> 全量召回张量与原 GPU KV 池逐字节比对 **0 字节差异**。在 48 层 MoE（TP=8 单卡 16 KB/页）64K 上下文（1,536 MB KV）下，`musa_kvcacheio` 将总召回耗时从 `835.2 ms` 压缩至 **`40.0 ms`（20.86× H2D / 21.28× D2H，41.5 GB/s）**。

---

## Q6：原生 MUSA VMM `sleep_mode` 与 MUSA 5.2 静默陷阱审计

1. **原生 MUSA VMM 休眠/唤醒（RL 共卡底座）**：在 `mp_22` + Driver 5.2.0 上实测 `muMemAddressReserve` / `muMemCreate` / `muMemMap` / `muMemSetAccess`——分配 **16 GiB** 并捕获触及该虚拟地址的 MUSA Graph 后，`sleep()` 仅 **7.41 ms** 真实释放 **15.90 GiB** 物理显存；`wake()` + 异步清零脏页耗时 **28.99 ms**，直接回放同一个 MUSA Graph（**0 重捕获**）输出逐位一致！
2. **MUSA 5.2 跨进程 IPC 子切片丢失偏移陷阱**：在 GPU 4 → GPU 5 跨进程实测复现：对 `+4 MiB` 子切片直接调 `musaIpcGetMemHandle` 会静默丢失偏移读回基址脏数据（`111111` 而非 `777777`）；改用 `muMemGetAddressRange_v2` 解析真实基址+字节偏移后 100% 恢复 `777777`（0 字节差异）。
3. **另捕获 2 条框架静默坑**（详见 [`docs/TROUBLESHOOTING.md`](TROUBLESHOOTING.md)）：`MCCL` `float64 ReduceOp.MAX` 静默返回 `1.0`；`muDNN v3400` 设备端 `Binary::Run EQ` 不支持 `UINT16`。

---

## 复现方式

```bash
git clone https://github.com/lx6800/s4000-infra.git
cd s4000-infra
pip install --no-build-isolation --no-deps -e .
s4000-opt doctor
bash scripts/verify_all.sh
```
