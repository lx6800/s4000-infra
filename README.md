# s4000-infra (`s4000-opt`)

> 面向 **8×摩尔线程 MTT S4000（`mp_22`，单卡 56 MPs / 48 GiB GDDR6，整机 384 GiB）** 的大模型推理、底层算子、PCIe Gen5 KV 卸载、原生 MUSA VMM `sleep_mode` 与硬件诊断开源工具包。
> 对应 CNGPU Infra 认领 Issue：[cngpu/cngpu.github.io#2](https://github.com/cngpu/cngpu.github.io/issues/2)

所有数据均在真实 **8×MTT S4000** 节点上实测产生，原始 JSON 均保存在 [`results/`](results/)，可通过 [`scripts/verify_all.sh`](scripts/verify_all.sh) 或单条命令一键复现。

---

## 核心实测成果一览（8×MTT S4000 · `mp_22`）

| 领域 | 关键真机实测结论 | 复现脚本 & 原始数据 |
|---|---|---|
| **微架构 Roofline** | **24 MB L2 缓存**（峰值拷贝 **780.52 GB/s**，32 MB 处跌落至 555.6 GB/s）；GDDR6 持续带宽 **699.89 GB/s**（标称 768 GB/s 的 **91.1%**）；8192³ GEMM **BF16 77.35 / FP16 76.80 / FP32 16.14 TFLOPS**；`5120×5120` BF16 Ridge Point 在 **`M ≈ 256`**（`M=4..128` 仅达 ~35% GDDR6 带宽） | [`phase1_roofline.py`](benchmarks/phase1_roofline.py), [`phase1_l2_and_int8.py`](benchmarks/phase1_l2_and_int8.py) → [`results/phase1_roofline.json`](results/phase1_roofline.json), [`results/phase1_l2_int8_exhaustive.json`](results/phase1_l2_int8_exhaustive.json) |
| **启动悬崖 & 图句柄** | Eager 单算子发射 **16.5–18.2 µs/op** → MUSA Graph 回放 **4.20–4.38 µs/op**（**3.96×**）；Driver 5.2.0 在 `mp_22` 上实测至 **2,600 个 16-op 多算子活跃图无驱逐抖动**，但固定显存开销 **+0.51 MiB/图**（2,600 图占 +1.53 GiB/卡） | [`phase1_launch_and_graph.py`](benchmarks/phase1_launch_and_graph.py), [`phase3_deep_graph_cap.py`](benchmarks/phase3_deep_graph_cap.py) → [`results/phase3a_deep_graph_cap.json`](results/phase3a_deep_graph_cap.json) |
| **8 卡互联 & 多流铁律** | 本机纯 PCIe 拓扑 56/56 全 P2P：同交换域 `MPB`（0–3/4–7）**45.78 GB/s** vs 跨主桥 `NODE` **31.36 GB/s**；PCIe Gen5 DMA **55.18 / 56.21 GB/s**；**多流铁律**：**PCIe DMA + GEMM 重叠 99.4%–100%**，而 **MCCL + GEMM 仅 1.8%–3.6%**（即使计算仅占 16/56 MPs 留空 40 MP 仍为 **0.5%**） | [`phase1_comm_and_pcie.py`](benchmarks/phase1_comm_and_pcie.py), [`phase1_mccl_bench.py`](benchmarks/phase1_mccl_bench.py), [`phase2_overlap.py`](benchmarks/phase2_overlap.py), [`phase2b_sm_disjoint_overlap.py`](benchmarks/phase2b_sm_disjoint_overlap.py) |
| **vLLM-MUSA 真机服务** | 定位 S4000 致命默认坑：`Qwen/Qwen3-1.7B`（BF16）默认 `block_size=16` 下 BS=8 暴跌至 **11.1 tok/s**，切至 **`block_size=32` + `VLLM_USE_DEEP_GEMM_E8M0=0`** 立即恢复 **36.2×（401.9 tok/s）** 且初始化快 5.2×；`FULL_DECODE_ONLY` 预算图使 BS=1 再提速 **+16.0%**；**8×S4000（TP=8）BS=64 稳定 2,252.9 out / 5,420.9 total tok/s** | [`phase3_vllm_benchmark.py`](benchmarks/phase3_vllm_benchmark.py) → [`results/phase3_tp1_eager_fa.json`](results/phase3_tp1_eager_fa.json), [`results/phase3_tp4_graph_budgeted_fa.json`](results/phase3_tp4_graph_budgeted_fa.json), [`results/phase3_tp8_graph_budgeted_fa.json`](results/phase3_tp8_graph_budgeted_fa.json) |
| **原生 `mp_22` 融合核** | `mcc --offload-arch=mp_22 -O3 -fno-fast-math` 手写 5 个纯 `extern "C"` 融合核：**Add+RMSNorm 3.06×**（残差 100% 逐比特一致）、**Add+RMSNorm+INT8 动态量化 4.52×**、**SwiGLU 反向训练核 4.58×**、掩码安全 **TopK-Softmax 1.60×**（`-inf/NaN` **0/64 重复专家 ID**）、**SiLU+Mul 1.24×**（全量 65,536 有限位模式 0 NaN） | [`phase4_fused_kernel_audit.py`](benchmarks/phase4_fused_kernel_audit.py), [`phase4b_moe_int8_audit.py`](benchmarks/phase4b_moe_int8_audit.py) → [`results/phase4_fused_kernels.json`](results/phase4_fused_kernels.json), [`results/phase4b_moe_int8_train.json`](results/phase4b_moe_int8_train.json) |
| **`musa_kvcacheio` 引擎** | `uint4` GPU Gather/Scatter + 单次连续 PCIe Gen5 DMA + RAII `MusaDeviceGuard`：**5 卡全双工并发 100/100 次传输、0 字节差异**；16 KB 页 **D2H 25.47×（1.57 → 39.94 GB/s）/ H2D 25.67×（1.53 → 39.33 GB/s）**，64 KB 页 **6.72× / 6.76×** | [`bench_kvcacheio.py`](benchmarks/bench_kvcacheio.py) → [`results/phase5_kvcacheio.json`](results/phase5_kvcacheio.json) |
| **VMM `sleep_mode` & IPC** | 原生 `muMemCreate`/`muMemMap` 实测 **16 GiB 休眠 7.41 ms 释放 15.90 GiB**、唤醒异步清零 **28.99 ms**、**0 计算图重捕获**且输出一致；真机复现并修复 MUSA 5.2 跨进程 IPC 子切片丢失 `+4 MiB` 偏移静默读错陷阱（`muMemGetAddressRange_v2` 恢复 0 字节差异） | [`bench_vmm_and_ipc.py`](benchmarks/bench_vmm_and_ipc.py) → [`results/phase6_vmm_and_ipc.json`](results/phase6_vmm_and_ipc.json) |
| **诊断与剖面 CLI** | `s4000-opt doctor` 一键体检 8 卡硬件、驱动/SDK ABI、拓扑、56/56 P2P、VMM/IPC 与 `/dev/shm`；`s4000-opt profile` 采集 PrivateUse1/MUPTI 核剖面（证实未融合 MLP 中胶水算子占 84.4% GPU 时间） | `s4000-opt doctor` / `s4000-opt profile` → [`results/doctor_8x_s4000.json`](results/doctor_8x_s4000.json), [`results/profile_mlp_128.json`](results/profile_mlp_128.json) |

---

## 实测硬件与软件环境

所有实测均在以下 **8×MTT S4000** 真机环境完成：

- **GPU**：8 × 摩尔线程 MTT S4000（Physical，`mp_22`，单卡 56 MPs / 48 GiB GDDR6，整机 384 GiB，PCIe Gen5 x16）
- **机内拓扑**：纯 PCIe 双交换域（GPU 0–3 `MPB`、GPU 4–7 `MPB`，跨组 `NODE`），56/56 有向 GPU 对均支持 P2P
- **CPU & 内存**：128 vCPU Intel(R) Xeon(R) Gold 6430 / 1.0 TiB RAM / 400 GiB `/dev/shm`
- **操作系统**：Ubuntu 22.04.5 LTS（Linux 5.15.0，容器环境）
- **驱动与 SDK**：Driver `5.2.0-server` / `mthreads-gmi 2.4.2` / MUSA Toolkit `5.2.0`（`mcc 5.2.0`, `libmccl 2.11.4`, `libmudnn 3.4.0.0`, `libmublas 1.13.0`, `libmupti 1.3.0`）
- **Python 与基础框架**（系统 `/usr/bin/python3`）：
  - Python `3.10.12`
  - `torch`: `2.11.0.post1`
  - `torch_musa`: `2.11.0.post1+b431668`
  - `vllm`: `0.29.1.dev0+g98dff2a.d20260926`（`vllm-musa`）
  - `triton`: `3.2.0` / `transformers`: `5.13.0`

---

## 快速上手与一键复现

### 1. 安装（零侵入，支持 `S4000_OPT_ENABLE=1`）

```bash
git clone https://github.com/lx6800/s4000-infra.git
cd s4000-infra
pip install --no-build-isolation --no-deps -e .
```

### 2. 硬件体检与 MUPTI 核剖面

```bash
s4000-opt doctor -o results/doctor_8x_s4000.json
s4000-opt profile --device musa:0 --tokens 128 --hidden-size 5120 -o results/profile_mlp_128.json
```

### 3. 一键全量复现（微基准 → 重叠审计 → 融合算子 → KV 卸载 → VMM/IPC）

```bash
bash scripts/verify_all.sh
```

### 4. 真机 vLLM-MUSA 端到端实测（`Qwen/Qwen3-1.7B` BF16，TP=1 / TP=4 / TP=8）

```bash
# TP=1 预算 MUSA Graph（必须 block_size=32 + FLASH_ATTN）
MUSA_VISIBLE_DEVICES=0 python3 benchmarks/phase3_vllm_benchmark.py \
  --model /path/to/Qwen3-1.7B --tp 1 --mode graph_budgeted \
  --backend FLASH_ATTN --block-size 32 --batches 1,8,32,64 --output-len 64 \
  -o results/phase3_tp1_graph_budgeted_fa.json

# TP=4 同 PCIe 交换域（GPUs 4,5,6,7）
MUSA_VISIBLE_DEVICES=4,5,6,7 python3 benchmarks/phase3_vllm_benchmark.py \
  --model /path/to/Qwen3-1.7B --tp 4 --mode graph_budgeted \
  --backend FLASH_ATTN --block-size 32 --batches 1,8,32,64 --output-len 64 \
  -o results/phase3_tp4_graph_budgeted_fa.json

# TP=8 整机 8×MTT S4000
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 benchmarks/phase3_vllm_benchmark.py \
  --model /path/to/Qwen3-1.7B --tp 8 --mode graph_budgeted \
  --backend FLASH_ATTN --block-size 32 --batches 1,8,32,64 --output-len 64 \
  --gpu-mem-util 0.45 -o results/phase3_tp8_graph_budgeted_fa.json
```

---

## 详细实测数据摘要

### 1. 真机 vLLM-MUSA 端到端吞吐（`Qwen/Qwen3-1.7B`，BF16，output_len=64）

| 配置 | Init/Capture | BS=1 Out (tok/s) | BS=8 Out (tok/s) | BS=32 Out (tok/s) | BS=64 Out / Total (tok/s) |
|---|---:|---:|---:|---:|---:|
| TP=1 Eager（**默认 `block_size=16` 坑**） | 56.6 s | 9.8 | **11.1** | — | — |
| TP=1 Eager（`block_size=32`, `FLASH_ATTN`） | **10.8 s** | 59.2 | **401.9 (36.2×)** | 1,080.9 | 1,539.7 / 3,704.9 |
| TP=1 Graph Budgeted（`FULL_DECODE_ONLY`） | 81.3 s | **68.7 (+16.0%)** | 397.3 | 1,045.8 | 1,476.3 / 3,552.4 |
| TP=4 同交换域 `MPB`（GPUs 4–7） | 93.5 s | 61.2 | 408.9 | 1,395.0 | 2,182.9 / 5,252.7 |
| **TP=8 整机 8×S4000（GPUs 0–7）** | 94.2 s | 63.5 | 400.4 | 1,392.3 | **2,252.9 / 5,420.9** |

### 2. PCIe Gen5 KV Cache 卸载引擎 `musa_kvcacheio`（32 MiB 批次）

| 单页大小 | 页数 | Stock D2H | `musa_kvcacheio` D2H | D2H 加速 | Stock H2D | `musa_kvcacheio` H2D | H2D 加速 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **16 KB** | 2,048 | 1.57 GB/s | **39.94 GB/s** | **25.47×** | 1.53 GB/s | **39.33 GB/s** | **25.67×** |
| **32 KB** | 1,024 | 3.09 GB/s | **39.87 GB/s** | **12.92×** | 3.02 GB/s | **39.16 GB/s** | **12.95×** |
| **64 KB** | 512 | 5.93 GB/s | **39.83 GB/s** | **6.72×** | 5.80 GB/s | **39.24 GB/s** | **6.76×** |
| **128 KB** | 256 | 11.68 GB/s | **39.51 GB/s** | **3.38×** | 11.39 GB/s | **39.08 GB/s** | **3.43×** |
| **256 KB** | 128 | 19.51 GB/s | **39.34 GB/s** | **2.02×** | 18.83 GB/s | **38.64 GB/s** | **2.05×** |
| **512 KB** | 64 | 24.87 GB/s | **38.85 GB/s** | **1.56×** | 23.33 GB/s | **38.66 GB/s** | **1.66×** |

> 5 卡全双工并发压测（GPUs `0, 4, 5, 6, 7`，每卡 10 轮同时 D2H + H2D）：**100/100 通过，0 字节差异**。

### 3. 原生 `mp_22` MUSA C++ 融合核（`mcc --offload-arch=mp_22 -O3 -fno-fast-math`）

| 算子 | 精度 & 典型形状 | PyTorch Eager | `mp_22` 融合核 | 加速比 | 精度/安全校验 |
|---|---|---:|---:|---:|---|
| `fused_add_rmsnorm` | BF16 / FP16, `T=128, H=5120` | 238.2 µs | **77.7–78.6 µs** | **3.03×–3.06×** | 残差 **100% 逐比特一致** |
| `fused_add_rmsnorm_int8` | BF16→INT8, `T=128, H=8192` | 405.6 µs | **89.8 µs** | **4.52×** | `max_q_diff ≤ 1`, `scale_rel ≤ 2.5e-7` |
| `fused_swiglu_bwd`（训练） | BF16, `T=4096, D=13824` | 3,895.8 µs | **850.7 µs** | **4.58×** | 与 Autograd 精度对齐 |
| `fused_topk_softmax`（MoE） | FP32, `E=64, K=6, T=128` | 125.2 µs | **78.5 µs** | **1.60×** | `id_exact=True`，`-inf/NaN` **0/64 重复 ID** |
| `fused_silu_and_mul` | BF16, `T=128, D=4096` | 96.0 µs | **77.1 µs** | **1.24×** | 全量 65,536 有限位模式 **0 NaN** |

---

## 仓库目录结构

```text
s4000-infra/
├── pyproject.toml                     # 可编辑安装配置（pip install -e .，注册 s4000-opt CLI）
├── s4000_opt/
│   ├── cli.py                         # s4000-opt doctor / profile CLI
│   ├── doctor.py                      # 8卡硬件、拓扑、56/56 P2P、VMM/IPC 与 SDK 一键巡检
│   ├── profile.py                     # PrivateUse1 / MUPTI 核剖面采集
│   ├── graph_budget.py                # 自适应几何 MUSA Graph 分桶与 S4000_OPT_ENABLE=1
│   ├── ops.py / kvcacheio.py / vmm.py # Python 零 ABI 依赖封装
│   └── csrc/                          # 原生 mp_22 MUSA C++ 源码（-fno-fast-math）
│       ├── s4000_fused_ops.mu         # Add+RMSNorm / SiLU+Mul
│       ├── s4000_moe_int8_ops.mu      # Add+RMSNorm+INT8 / Mask-Safe TopK-Softmax / SwiGLU-Bwd
│       ├── kvcacheio_kernels.mu       # uint4 GPU Gather/Scatter + RAII MusaDeviceGuard
│       ├── s4000_vmm_ipc.mu           # 原生 VMM sleep_mode + muMemGetAddressRange_v2 安全 IPC
│       └── s4000_sm_disjoint.mu       # 限 MP 并发硬件边界探针
├── benchmarks/                        # Phase 1–6 全套可复现基准与审计脚本
├── results/                           # 8×MTT S4000 真机原始 JSON 实测数据
├── docs/TROUBLESHOOTING.md            # 7 条实测驱动/框架陷阱与 S4000 vs S5000 边界对照
└── scripts/verify_all.sh              # 一键端到端复验脚本
```

详见 **[`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)** 查看 7 条已复现并解决的驱动/框架陷阱（`block_size=16` 36.2× 崩塌、`TRITON_ATTN` 崩溃、`torch._int_mm` 0.50 TOPS 回退、MUSA 5.2 IPC 子切片丢失偏移、MCCL `float64 MAX` 返回 `1.0`、`muDNN UINT16 EQ` 报错等）。

## 许可证

本项目采用 [Apache-2.0](LICENSE) 开源许可证。
