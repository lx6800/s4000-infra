# s4000-infra (`s4000-opt`)

> 面向 **8×摩尔线程 MTT S4000（`mp_22`，单卡 56 MPs / 48 GiB GDDR6，整机 384 GiB）** 的大模型推理、底层算子、自研 P2P AllReduce、PCIe Gen5 KV 卸载、原生 MUSA VMM `sleep_mode` 与硬件诊断开源工具包。
>
> - 技术长文：**[《解剖摩尔线程 MTT S4000（mp_22）》](docs/DISSECTING_MTT_S4000.md)**（Q1–Q6 全栈硬件实测剖析）
> - 排障手册：**[10 条 8×S4000 实测驱动/框架陷阱与 S4000 vs S5000 边界对照](docs/TROUBLESHOOTING.md)**
> - 对应 CNGPU Infra 认领 Issue：[cngpu/cngpu.github.io#2](https://github.com/cngpu/cngpu.github.io/issues/2)

所有数据均在真实 **8×MTT S4000** 节点上实测产生，原始 JSON 均保存在 [`results/`](results/)（共 **28 份原始实测数据**），可通过 [`scripts/verify_all.sh`](scripts/verify_all.sh) 或单条命令一键复现。

---

## 核心实测成果一览（8×MTT S4000 · `mp_22`）

| 领域 | 关键真机实测结论 | 复现脚本 & 原始数据 |
|---|---|---|
| **微架构 Roofline** | **24 MB L2 缓存**（峰值拷贝 **780.52 GB/s**，32 MB 溢出至 555.6 GB/s）；GDDR6 持续带宽 **699.89 GB/s（91.1%）**；8192³ GEMM **BF16 77.35 / FP16 76.80 / FP32 16.14 TFLOPS**；`5120×5120` Ridge Point 在 `M ≈ 256`；捕获 TF32 不生效与 `torch._int_mm` 0.50 TOPS 回退陷阱 | [`phase1_roofline.py`](benchmarks/phase1_roofline.py), [`phase1_l2_and_int8.py`](benchmarks/phase1_l2_and_int8.py) → [`results/phase1_roofline.json`](results/phase1_roofline.json), [`results/phase1_l2_int8_exhaustive.json`](results/phase1_l2_int8_exhaustive.json) |
| **启动悬崖 & 图句柄** | Eager **16.5–18.2 µs/op** → MUSA Graph **4.20–4.38 µs/op（3.96×）**；Driver 5.2.0 在 `mp_22` 上实测至 **2,600 个 16-op 多算子图无驱逐抖动**，线性显存成本 **+0.51 MiB/图**（2,600 图占 +1.53 GiB/卡） | [`phase1_launch_and_graph.py`](benchmarks/phase1_launch_and_graph.py), [`phase3_deep_graph_cap.py`](benchmarks/phase3_deep_graph_cap.py) → [`results/phase3a_deep_graph_cap.json`](results/phase3a_deep_graph_cap.json) |
| **多流重叠铁律** | **PCIe Gen5 DMA + GEMM 重叠 99.4%–100%**；而 **MCCL + GEMM 仅 1.8%–3.6%**——即使将计算核限制在仅 **16/56 MPs（留空 40 MP）仍为 0.5%**，证实 `mp_22` 调度层串行化计算与 MCCL | [`phase2_overlap.py`](benchmarks/phase2_overlap.py), [`phase2b_sm_disjoint_overlap.py`](benchmarks/phase2b_sm_disjoint_overlap.py) → [`results/phase2_overlap.json`](results/phase2_overlap.json), [`results/phase2b_sm_disjoint_overlap.json`](results/phase2b_sm_disjoint_overlap.json) |
| **vLLM-MUSA 真机服务** | 定位并修复默认 `block_size=16` **36.2× 崩塌**（BS=8 `11.1→401.9 tok/s`，初始化快 5.2×）；**36 层 `Qwen3-8B` BF16** 同交换域 TP=4 达 **1,148.3 out / 2,763.0 total tok/s（+84.3% vs TP=1）**；**`Qwen3-1.7B` TP=8 整机 8×S4000** 稳定 **2,252.9 out / 5,420.9 total tok/s** | [`phase3_vllm_benchmark.py`](benchmarks/phase3_vllm_benchmark.py) → [`results/phase3_qwen3_8b_tp4_graph.json`](results/phase3_qwen3_8b_tp4_graph.json), [`results/phase3_tp8_graph_budgeted_fa.json`](results/phase3_tp8_graph_budgeted_fa.json) |
| **自研 P2P AllReduce** | 针对纯 PCIe 上 MCCL 仅 6.2–8.3 GB/s 的瓶颈，手写 1-Shot + 2-Shot P2P 核（`max_err=0.0`）：**2 卡 5.46×（38.02 GB/s）**、**4 卡 `MPB` 4.65×（Decode 23.5 µs / Prefill 24.66 GB/s）**、**8 卡 3.83×（Decode 38.8 µs / Prefill 8.47 GB/s）** | [`phase5c_p2p_car_vs_mccl.py`](benchmarks/phase5c_p2p_car_vs_mccl.py) → [`results/phase5c_p2p_car_vs_mccl.json`](results/phase5c_p2p_car_vs_mccl.json) |
| **原生 `mp_22` 融合核** | `mcc --offload-arch=mp_22 -O3 -fno-fast-math` 6 套纯 `extern "C"` 核：**3D Vision RoPE 5.28×**（零除法重构较 `int64` 除法初版快 ~10×）、**SwiGLU-Bwd 4.58×**、**Add+RMSNorm+INT8 4.52×**、**Add+RMSNorm 3.06×**（残差逐比特一致）、掩码安全 **TopK-Softmax 1.60×**（0 重复 ID）、**SiLU+Mul 1.24×**（65,536 有限位模式 0 NaN） | [`phase4_fused_kernel_audit.py`](benchmarks/phase4_fused_kernel_audit.py), [`phase4b_moe_int8_audit.py`](benchmarks/phase4b_moe_int8_audit.py), [`phase6b_vision_rope_3d.py`](benchmarks/phase6b_vision_rope_3d.py) |
| **`musa_kvcacheio` 引擎** | `uint4` GPU Gather/Scatter + 单次连续 PCIe Gen5 DMA + RAII `MusaDeviceGuard`：**5 卡全双工 100/100 零字节差异**；16 KB 页 **D2H 25.47× / H2D 25.67×**；**16K 前缀召回较 vLLM 冷预填充 TTFT 加速 65.52×（2,856.7 → 43.6 ms）**；48 层 MoE 64K 提速 **21.28×（41.5 GB/s）** | [`bench_kvcacheio.py`](benchmarks/bench_kvcacheio.py), [`phase5b_vllm_kv_offload_e2e.py`](benchmarks/phase5b_vllm_kv_offload_e2e.py) → [`results/phase5_kvcacheio.json`](results/phase5_kvcacheio.json), [`results/phase5b_kv_offload_e2e.json`](results/phase5b_kv_offload_e2e.json) |
| **VMM `sleep_mode` & IPC** | 原生 `muMemCreate`/`muMemMap` 实测 **16 GiB 7.41 ms 休眠释放 15.90 GiB**、**28.99 ms 唤醒清零**、**0 计算图重捕获**；真机复现并修复 MUSA 5.2 跨进程 IPC 子切片丢失 `+4 MiB` 偏移静默读错陷阱（`muMemGetAddressRange_v2` 恢复 0 字节差异） | [`bench_vmm_and_ipc.py`](benchmarks/bench_vmm_and_ipc.py) → [`results/phase6_vmm_and_ipc.json`](results/phase6_vmm_and_ipc.json) |
| **诊断与剖面 CLI** | `s4000-opt doctor` 一键体检 8 卡硬件、驱动/SDK ABI、拓扑、56/56 P2P、VMM/IPC；`s4000-opt profile` 采集 PrivateUse1/MUPTI 核剖面（证实未融合 MLP 中胶水算子占 84.4% GPU 时间） | `s4000-opt doctor` / `s4000-opt profile` → [`results/doctor_8x_s4000.json`](results/doctor_8x_s4000.json), [`results/profile_mlp_128.json`](results/profile_mlp_128.json) |

---

## 实测硬件与软件环境

- **GPU**：8 × 摩尔线程 MTT S4000（Physical，`mp_22`，单卡 56 MPs / 48 GiB GDDR6，整机 384 GiB，PCIe Gen5 x16）
- **机内拓扑**：纯 PCIe 双交换域（GPU 0–3 `MPB`、GPU 4–7 `MPB`，跨组 `NODE`），56/56 有向 GPU 对均支持 P2P
- **CPU & 内存**：128 vCPU Intel(R) Xeon(R) Gold 6430 / 1.0 TiB RAM / 400 GiB `/dev/shm`
- **操作系统**：Ubuntu 22.04.5 LTS（Linux 5.15.0，容器环境）
- **驱动与 SDK**：Driver `5.2.0-server` / `mthreads-gmi 2.4.2` / MUSA Toolkit `5.2.0`（`mcc 5.2.0`, `libmccl 2.11.4`, `libmudnn 3.4.0.0`, `libmublas 1.13.0`, `libmupti 1.3.0`）
- **Python 与基础框架**（系统 `/usr/bin/python3`）：Python `3.10.12`、`torch 2.11.0.post1`、`torch_musa 2.11.0.post1+b431668`、`vllm 0.29.1.dev0.musa`、`triton 3.2.0`

---

## 快速上手与一键复现

```bash
git clone https://github.com/lx6800/s4000-infra.git
cd s4000-infra
pip install --no-build-isolation --no-deps -e .

# 1. 硬件体检 & MUPTI 核剖面
s4000-opt doctor -o results/doctor_8x_s4000.json
s4000-opt profile --device musa:0 --tokens 128 --hidden-size 5120 -o results/profile_mlp_128.json

# 2. 一键全量复现（11 阶段：Roofline -> 重叠 -> 融合算子 -> KV 卸载 -> P2P AllReduce -> VMM/IPC）
bash scripts/verify_all.sh

# 3. 真机 vLLM-MUSA 生产基准（Qwen3-8B BF16，同交换域 TP=4，必须 block_size=32 + FLASH_ATTN）
MUSA_VISIBLE_DEVICES=4,5,6,7 python3 benchmarks/phase3_vllm_benchmark.py \
  --model /path/to/Qwen3-8B --tp 4 --mode graph_budgeted \
  --backend FLASH_ATTN --block-size 32 --batches 1,8,32,64 --output-len 64 \
  --gpu-mem-util 0.65 -o results/phase3_qwen3_8b_tp4_graph.json
```

---

## 仓库目录结构

```text
s4000-infra/
├── pyproject.toml                         # 可编辑安装配置（pip install -e .，注册 s4000-opt CLI）
├── s4000_opt/
│   ├── cli.py / doctor.py / profile.py    # s4000-opt doctor / profile CLI
│   ├── graph_budget.py / vllm_hooks.py    # 自适应 MUSA Graph 分桶与零侵入运行时钩子
│   ├── ops.py / kvcacheio.py / vmm.py / p2p_allreduce.py
│   └── csrc/                              # 6 套原生 mp_22 MUSA C++ 源码（-fno-fast-math）
│       ├── s4000_fused_ops.mu             # Add+RMSNorm / SiLU+Mul
│       ├── s4000_moe_int8_ops.mu          # Add+RMSNorm+INT8 / Mask-Safe TopK-Softmax / SwiGLU-Bwd
│       ├── s4000_vision_rope_3d.mu        # 零除法 2D Grid 3D Vision RoPE（前反向 5.28×）
│       ├── s4000_p2p_allreduce.mu         # 1-Shot / 2-Shot P2P AllReduce（最高 5.46× vs MCCL）
│       ├── kvcacheio_kernels.mu           # uint4 GPU Gather/Scatter + RAII MusaDeviceGuard
│       ├── s4000_vmm_ipc.mu               # 原生 VMM sleep_mode + muMemGetAddressRange_v2 安全 IPC
│       └── s4000_sm_disjoint.mu           # 限 MP 并发硬件边界探针
├── benchmarks/                            # 18 个可复现基准与真机审计脚本
├── results/                               # 28 份 8×MTT S4000 真机原始 JSON 实测数据
├── docs/
│   ├── DISSECTING_MTT_S4000.md            # 技术长文《解剖摩尔线程 MTT S4000（mp_22）》
│   └── TROUBLESHOOTING.md                 # 10 条实测驱动/框架陷阱与 S4000 vs S5000 边界对照
└── scripts/verify_all.sh                  # 一键 11 阶段端到端复验脚本
```

## 许可证

本项目采用 [Apache-2.0](LICENSE) 开源许可证。
