# s4000-infra (`s4000-opt`)

> 面向 **摩尔线程 MTT S4000（`mp_22`，单卡 56 MPs / 48 GiB GDDR6，8 卡整机 384 GiB）** 的大模型推理、量化算子、128K INT8 KV 注意力、投机解码验证、非 FP8 视频 DiT 加速、无光追硬件蒙特卡洛路径追踪、生产级多进程 IPC 通信、PCIe Gen5 KV 卸载、原生 MUSA VMM `sleep_mode` 与硬件诊断开源全栈基础设施。
>
> - 技术长文：**[《解剖摩尔线程 MTT S4000（mp_22）》](docs/DISSECTING_MTT_S4000.md)**（Q1–Q6 全栈硬件实测剖析）
> - 排障手册：**[10 条 8×S4000 实测驱动/框架陷阱与 S4000 vs S5000 边界对照](docs/TROUBLESHOOTING.md)**
> - 对应 CNGPU Infra 认领 Issue：[cngpu/cngpu.github.io#2](https://github.com/cngpu/cngpu.github.io/issues/2)

所有数据均在真实 **MTT S4000（`mp_22`）** 真机上实测产生，原始 JSON 均保存在 [`results/`](results/)（共 **34 份原始实测数据**），可通过 [`scripts/verify_all.sh`](scripts/verify_all.sh)（17 阶段）或单条命令一键复现。

---

## v0.2.0 六维原生 `mp_22` 突破（Phase 7 全新实测）

针对无原生 FP8、无硬件 RT 光追核、纯 PCIe 互联与 `torch._int_mm` 0.50 TOPS 回退等 `mp_22` 硬件特点，从零手写 **6 套全新纯 `mcc --offload-arch=mp_22 -O3 -fno-fast-math` 引擎**：

| 突破方向 | 关键真机实测结论 | 复现脚本 & 原始数据 |
|---|---|---|
| **W4A16 (g128) & W8A16 Decode GEMV** | 直击 Phase 1 发现的 `mublas` 低 batch 带宽墙与 `torch._int_mm` 0.50 TOPS 回退：零 smem/零屏障 + 代数因式分解反量化核实现 **W4A16 最高 2.49×（Qwen3-32B Attn `131.2→52.7 µs`、Qwen3-8B QKV `110.4→49.3 µs`，3.76× 权重压缩，Cos 0.995）**、**W8A16 最高 1.87× / 481.6 GB/s（Cos 0.99996）** | [`phase7a_w4a16_w8a16_gemv.py`](benchmarks/phase7a_w4a16_w8a16_gemv.py) → [`results/phase7a_w4a16_w8a16_gemv.json`](results/phase7a_w4a16_w8a16_gemv.json) |
| **128K Paged INT8 KV + GQA-Fused Split-K 注意力** | 结合 `block_size=32` 最优页大小 + 逐 token/head 动态对称 INT8 量化（**1.94× KV 显存压缩**，36 层 128K 由 18.4→9.2 GiB）+ GQA 共享读取（减少 4× 越过 24 MB L2 的 GDDR6 流量）：**4K–131,072（128K）全程 Cosine 0.999955–0.999958**，128K 连续 **500 步压测 0/500 NaN/Inf** | [`phase7b_int8_kv_128k.py`](benchmarks/phase7b_int8_kv_128k.py) → [`results/phase7b_int8_kv_128k.json`](results/phase7b_int8_kv_128k.json) |
| **零同步投机解码 / MTP 验证核** | 面向 Qwen3 `V=151,936` 词表融合 `uint4` 流式 Argmax/Online-LSE + 接受前缀判定 + Bonus 采样，消除每步 6–12 次 eager 启动开销与 FP32 中间显存：**Greedy/MTP 最高 2.31×（`192.1→83.2 µs`）**、**随机拒绝采样最高 1.89×（`410.8→217.5 µs`，零 FP32 Softmax 临时缓冲）**，5 组 `(B=1..4, K=2..8)` 全量 100% 逐 token 精确一致 | [`phase7c_spec_verify_kernel.py`](benchmarks/phase7c_spec_verify_kernel.py) → [`results/phase7c_spec_verify_kernel.json`](results/phase7c_spec_verify_kernel.json) |
| **非 FP8 卡原生 INT8 Video-DiT 引擎（Wan2.2 风格）** | 单核融合 `AdaLN-Zero + Modulate + 动态 INT8 量化` 达 **8.32×–10.28×（Cos 1.0，scale 相对误差 3e-7）**；融合 `Gate-Residual + 下级 AdaLN + INT8` 达 **9.00×–11.47×（残差误差 0.0 逐比特一致）**；零除法 3D 时空视频 RoPE 达 **61.86×–68.16×**；**30 层 Wan2.2 720p 单去噪步节省 2.09 秒（非 GEMM 综合 30.66×）** | [`phase7d_dit_int8.py`](benchmarks/phase7d_dit_int8.py) → [`results/phase7d_dit_int8.json`](results/phase7d_dit_int8.json) |
| **无 RT 核原生 `mp_22` 蒙特卡洛路径追踪（多卡扩展）** | 纯 MUSA C++ 实现 8 弹跳 PBR（玻璃菲涅尔折射/全反射、粗糙金属、漫反射、面光源、ACES 色调映射）+ 交错扫描线异步多卡分片：**单卡 1,227.3 MRays/s**、**2 卡 2,388.3 MRays/s（1.96×）**、**3 卡 3,550.4 MRays/s（2.91× 线性扩展，1080p 64 SPP 10.44 FPS）**；`1920×1080 × 256 SPP`（13.6 亿光线）仅 **380.4 ms（3,574.4 MRays/s）** | [`phase7e_raytracer.py`](benchmarks/phase7e_raytracer.py) → [`results/phase7e_raytracer.json`](results/phase7e_raytracer.json) |
| **多进程生产加固版 `s4000_commx`** | 从单进程原型升级为真跨 OS 进程（`mp.spawn`）MUSA 5.2 偏移安全 IPC AllReduce：内置 **8 项内存/对齐/归属/越界/参数校验守卫（8/8 通过）**，实机验证真实 **`+4096 B` 子切片 IPC 偏移**零误差通信；**2 卡同域 MPB 跨进程较 MCCL 最高快 4.02×（32 MB `4,177.7→1,038.2 µs`，BusBW 32.32 GB/s，`max_err=0.0`）** | [`phase7f_commx_multiproc.py`](benchmarks/phase7f_commx_multiproc.py) → [`results/phase7f_commx_multiproc.json`](results/phase7f_commx_multiproc.json) |

![MTT S4000 原生 mp_22 路径追踪 1920x1080 256 SPP 实景渲染（无硬件光追核，3×S4000 380.4 ms / 3,574.4 MRays/s）](docs/assets/s4000_raytrace_1080p.png)

---

## v0.1.0 核心实测成果一览（8×MTT S4000 · `mp_22`）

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

- **GPU**：8 × 摩尔线程 MTT S4000（Physical，`mp_22`，单卡 56 MPs / 48 GiB GDDR6，整机 384 GiB，PCIe Gen5 x16；Phase 7 基准在 3 卡同域 MPB 节点验证，单卡核与多卡扩展可无缝复用于 8 卡）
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

# 2. 一键全量复现（17 阶段：Roofline -> 重叠 -> 融合核 -> KV 卸载 -> VMM/IPC -> Phase 7 六维突破）
bash scripts/verify_all.sh

# 3. 单独运行 Phase 7 新引擎基准
python3 benchmarks/phase7a_w4a16_w8a16_gemv.py     # W4A16 (g128) & W8A16 Decode GEMV
python3 benchmarks/phase7b_int8_kv_128k.py         # 128K Paged INT8 KV + GQA-Fused Split-K
python3 benchmarks/phase7c_spec_verify_kernel.py   # 投机解码/MTP 零同步验证核 (V=151,936)
python3 benchmarks/phase7d_dit_int8.py             # Wan2.2 INT8 Video-DiT (AdaLN+Q8 / 3D RoPE)
python3 benchmarks/phase7e_raytracer.py            # 无 RT 核蒙特卡洛路径追踪 (1080p 多卡扩展)
python3 benchmarks/phase7f_commx_multiproc.py      # 多进程加固 s4000_commx vs MCCL + 8 项安全守卫

# 4. 真机 vLLM-MUSA 生产基准（Qwen3-8B BF16，同交换域 TP=4，必须 block_size=32 + FLASH_ATTN）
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
│   ├── quant_gemv.py / int8_kv_attn.py / spec_verify.py
│   ├── dit_int8.py / raytracer.py / commx.py
│   └── csrc/                              # 12 套原生 mp_22 MUSA C++ 源码（-fno-fast-math）
│       ├── s4000_fused_ops.mu             # Add+RMSNorm / SiLU+Mul
│       ├── s4000_moe_int8_ops.mu          # Add+RMSNorm+INT8 / Mask-Safe TopK-Softmax / SwiGLU-Bwd
│       ├── s4000_vision_rope_3d.mu        # 零除法 2D Grid 3D Vision RoPE（前反向 5.28×）
│       ├── s4000_p2p_allreduce.mu         # 1-Shot / 2-Shot P2P AllReduce（最高 5.46× vs MCCL）
│       ├── kvcacheio_kernels.mu           # uint4 GPU Gather/Scatter + RAII MusaDeviceGuard
│       ├── s4000_vmm_ipc.mu               # 原生 VMM sleep_mode + muMemGetAddressRange_v2 安全 IPC
│       ├── s4000_sm_disjoint.mu           # 限 MP 并发硬件边界探针
│       ├── s4000_w4a16_w8a16_gemv.mu      # W4A16 (g128) & W8A16 Warp 协同解码 GEMV（2.49× / 481.6 GB/s）
│       ├── s4000_int8_kv_attn.mu          # 128K Paged INT8 KV + GQA-Fused Split-K FlashDecoding
│       ├── s4000_spec_verify.mu           # Qwen3 V=151,936 零同步投机解码/MTP 验证核（支持 MUSA Graph）
│       ├── s4000_dit_int8.mu              # Wan2.2 INT8 Video-DiT（AdaLN+Q8 10.28× / 3D RoPE 68.16×）
│       ├── s4000_raytracer.mu             # 无 RT 核蒙特卡洛路径追踪（3×S4000 3,574 MRays/s）
│       └── s4000_commx.mu                 # 多进程偏移安全 IPC AllReduce + 8 项内存/参数守卫（4.02×）
├── benchmarks/                            # 25 个可复现基准与真机审计脚本
├── results/                               # 34 份 MTT S4000 真机原始 JSON 实测数据
├── docs/
│   ├── assets/s4000_raytrace_1080p.png    # 3×S4000 1920x1080 256 SPP 蒙特卡洛路径追踪实景图
│   ├── DISSECTING_MTT_S4000.md            # 技术长文《解剖摩尔线程 MTT S4000（mp_22）》
│   └── TROUBLESHOOTING.md                 # 10 条实测驱动/框架陷阱与 S4000 vs S5000 边界对照
└── scripts/verify_all.sh                  # 一键 17 阶段端到端复验脚本
```

## 许可证

本项目采用 [Apache-2.0](LICENSE) 开源许可证。
