# s4000-infra (`s4000-opt`)

> 面向 **摩尔线程 MTT S4000（`mp_22`，单卡 56 MPs / 48 GiB GDDR6，8 卡整机 384 GiB）** 的 **全栈对标英伟达生态开源基础设施**——覆盖大模型推理/投机解码、8-bit 训练优化器、DeepSeek MLA / Mamba-2 SSM、GRPO 后训练防 OOM、多租户 Multi-LoRA、W4A16/W8A16 量化、128K INT8 KV、Wan2.2 INT8 视频 DiT、3D 高斯泼溅（3DGS）、无光追硬件多卡路径追踪、科学计算 HPC、多进程加固 IPC 通信、PCIe Gen5 KV 卸载与原生 MUSA VMM `sleep_mode`。
>
> - 技术长文：**[《解剖摩尔线程 MTT S4000（mp_22）》](docs/DISSECTING_MTT_S4000.md)**（Q1–Q6 全栈硬件实测剖析）
> - 排障手册：**[10 条 8×S4000 实测驱动/框架陷阱与 S4000 vs S5000 边界对照](docs/TROUBLESHOOTING.md)**
> - 对应 CNGPU Infra 认领 Issue：[cngpu/cngpu.github.io#2](https://github.com/cngpu/cngpu.github.io/issues/2)

所有数据均在真实 **MTT S4000（`mp_22`）** 节点上实测产生，原始 JSON 均保存在 [`results/`](results/)（共 **41 份原始实测数据**），含 **19 套原生 `mp_22` MUSA C++ 内核**，可通过 [`scripts/verify_all.sh`](scripts/verify_all.sh)（23 阶段）一键复现。

---

## v0.3.0 对标英伟达生态七大突破（Phase 8 全新实测）

把英伟达 CUDA 生态最核心的 **训练优化器、前沿架构、RLVR 后训练、3D 视觉、多租户推理、科学计算 HPC 与真机投机解码** 七大能力全部用纯 `mcc --offload-arch=mp_22 -O3 -fno-fast-math` 原生打通：

| 对标 NVIDIA 生态 | 原生 `mp_22` 引擎 | 真机实测核心结论 | 复现脚本 & 原始数据 |
|---|---|---|---|
| **`bitsandbytes` 8-bit 优化器** | `s4000_adamw8bit.mu` | Fused FP32 AdamW **3.88×（677.9 GB/s，跑满 96.9% GDDR6 带宽）**；Blockwise-256 8-bit AdamW **2.75× + 3.94× 优化器显存压缩**（8B 模型 `59.6→15.1 GiB`，100 步收敛 `loss_gap = 0.0`）；纯 BF16 随机舍入版 **2.74×**（零 FP32 主权重） | [`phase8a_adamw8bit.py`](benchmarks/phase8a_adamw8bit.py) → [`results/phase8a_adamw8bit.json`](results/phase8a_adamw8bit.json) |
| **`FlashMLA` + `mamba_ssm`** | `s4000_mla_and_ssm.mu` | **DeepSeek-V3 矩阵吸收 MLA**（`H=128, d_latent=512, d_rope=64`，较 MHA 省 **56.9× KV 显存**）：无屏障 128-bit 核较 Eager 快 **2.01×（4K）/ 1.68×（64K）**（`Cos 1.000000`）；**Mamba-2 Selective SSM 单核寄存器扫描**达 **60.3×–89.5×**（`423.7 ms→4.73 ms`，`Cos 1.000000`） | [`phase8b_mla_and_ssm.py`](benchmarks/phase8b_mla_and_ssm.py) → [`results/phase8b_mla_and_ssm.json`](results/phase8b_mla_and_ssm.json) |
| **`Liger-Kernel` GRPO/CE** | `s4000_fused_grpo_ce.mu` | 面向 Qwen3 `V=151,936` 词表零物化流式在线 LSE + 原地反向传播：`8,192` tokens 下 **CE 7.84× / GRPO+Schulman k3 KL 7.89×（`87.80→11.13 ms`）**，额外峰值显存从 **11.59 GiB → 0.000 GiB**！ | [`phase8c_grpo_ce.py`](benchmarks/phase8c_grpo_ce.py) → [`results/phase8c_grpo_ce.json`](results/phase8c_grpo_ce.json) |
| **3DGS 实时光栅化** | `s4000_3dgs_rasterizer.mu` | 零 CUDA 依赖纯 MUSA C++ 实现 Kerbl EWA 协方差投影 + 16×16 Tile 深度排序前向 Alpha 混合：**1080p 达 343.5 FPS（50K 高斯）/ 164.9 FPS（120K）/ 90.9 FPS（250K，270 万 Tile 对仅 11.0 ms）** | [`phase8d_3dgs.py`](benchmarks/phase8d_3dgs.py) → [`results/phase8d_3dgs.json`](results/phase8d_3dgs.json) |
| **`Punica` Multi-LoRA SGMV** | `s4000_punica_sgmv.mu` | 单 batch 并发服务 **16–64 个不同 LoRA 适配器**（`rank=16/32/64`）仅需 2 次核启动：较 PyTorch 循环提速 **93.7×–450.59×**（32 LoRA `25.16 ms→55.8 µs`，64 LoRA `50.91 ms→123.3 µs`，`Cos 0.999995`） | [`phase8e_punica_sgmv.py`](benchmarks/phase8e_punica_sgmv.py) → [`results/phase8e_punica_sgmv.json`](results/phase8e_punica_sgmv.json) |
| **科学计算 HPC 套件** | `s4000_hpc_suite.mu` | 2.5D 共享内存+Z 寄存器流水线 **`512³`（1.34 亿网格）3D 7-Point PDE Stencil 6.41×（28.64 GCells/s，精度 2.38e-7）**；共享内存分块 **`131,072` 体全对 N-Body（171.8 亿相互作用）仅 111.2 ms / 154.5 GInteractions/s / 3.09 TFLOPS FP32**（PyTorch 8K 以上 OOM） | [`phase8f_hpc_suite.py`](benchmarks/phase8f_hpc_suite.py) → [`results/phase8f_hpc_suite.json`](results/phase8f_hpc_suite.json) |
| **vLLM-MUSA 真机投机解码** | `phase8g_qwen3_8b_spec_decode.py` | 单卡 48 GiB MTT S4000 真机跑通 **`Qwen3-8B`（36 层 BF16）FULL MUSA Graph 投机解码 + 前缀缓存**：N-gram `k=3` **27.9→47.4 tok/s（1.70×，BS=4 115.9 tok/s，100% 贪婪逐字一致）**；N-gram `k=5` **48.3 tok/s（1.73×，BS=4 121.1 tok/s）**；**`Qwen3-1.7B` Draft `k=3` 36.6 tok/s（1.30×，逐字一致）**；前缀缓存命中 **1.69×** | [`phase8g_qwen3_8b_spec_decode.py`](benchmarks/phase8g_qwen3_8b_spec_decode.py) → [`results/phase8g_qwen3_8b_spec_decode.json`](results/phase8g_qwen3_8b_spec_decode.json) |

![MTT S4000 原生 mp_22 3D 高斯泼溅 1920x1080 实时渲染（120,000 3D Gaussians @ 164.9 FPS，零 CUDA 依赖）](docs/assets/s4000_3dgs_1080p.png)

---

## v0.2.0 六维原生 `mp_22` 突破（Phase 7 实测）

| 突破方向 | 关键真机实测结论 | 复现脚本 & 原始数据 |
|---|---|---|
| **W4A16 (g128) & W8A16 Decode GEMV** | 零 smem/零屏障 + 代数因式分解反量化核实现 **W4A16 最高 2.49×（Qwen3-32B Attn `131.2→52.7 µs`、3.76× 压缩、Cos `0.995`）**、**W8A16 最高 1.87× / 481.6 GB/s（Cos `0.99996`）** | [`phase7a_w4a16_w8a16_gemv.py`](benchmarks/phase7a_w4a16_w8a16_gemv.py) → [`results/phase7a_w4a16_w8a16_gemv.json`](results/phase7a_w4a16_w8a16_gemv.json) |
| **128K Paged INT8 KV + GQA-Fused Split-K** | `block_size=32` + 逐 token/head 动态对称 INT8 量化（**1.94× 显存压缩**）+ GQA 共享读取：**4K–131,072（128K）全程 Cosine `0.999955–0.999958`**，128K 连续 **500 步压测 0/500 NaN/Inf** | [`phase7b_int8_kv_128k.py`](benchmarks/phase7b_int8_kv_128k.py) → [`results/phase7b_int8_kv_128k.json`](results/phase7b_int8_kv_128k.json) |
| **零同步投机解码 / MTP 验证核** | 面向 Qwen3 `V=151,936` 词表：**Greedy/MTP 最高 2.31×（`192.1→83.2 µs`）**、**随机拒绝采样最高 1.89×（`410.8→217.5 µs`，零 FP32 中间显存）**，5 组 `(B=1..4, K=2..8)` 100% 精确一致 | [`phase7c_spec_verify_kernel.py`](benchmarks/phase7c_spec_verify_kernel.py) → [`results/phase7c_spec_verify_kernel.json`](results/phase7c_spec_verify_kernel.json) |
| **非 FP8 卡原生 INT8 Video-DiT（Wan2.2）** | `AdaLN-Zero+INT8` **10.28×（Cos `1.0`）**；`GateRes+AdaLN+INT8` **11.47×（残差 `0.0`）**；零除法 3D 视频 RoPE **68.16×**；**30 层 Wan2.2 720p 单去噪步省 2.09 秒（非 GEMM 综合 30.66×）** | [`phase7d_dit_int8.py`](benchmarks/phase7d_dit_int8.py) → [`results/phase7d_dit_int8.json`](results/phase7d_dit_int8.json) |
| **无 RT 核原生 `mp_22` 蒙特卡洛路径追踪** | 8 弹跳 PBR + 交错扫描线异步多卡分片：**单卡 1,227.3 → 2 卡 2,388.3 (1.96×) → 3 卡 3,550.4 MRays/s (2.91×, 1080p 64 SPP 10.44 FPS)**；`1920×1080 × 256 SPP`（13.6 亿光线）仅 **380.4 ms（3,574.4 MRays/s）** | [`phase7e_raytracer.py`](benchmarks/phase7e_raytracer.py) → [`results/phase7e_raytracer.json`](results/phase7e_raytracer.json) |
| **多进程生产加固版 `s4000_commx`** | 真跨 OS 进程（`mp.spawn`）MUSA 5.2 偏移安全 IPC AllReduce：内置 **8 项内存/对齐/归属/越界守卫（8/8 通过）**，实测 **`+4096 B` 子切片偏移**零误差；2 卡同域 MPB 最高快 **4.02× vs MCCL（32.32 GB/s，`max_err=0.0`）** | [`phase7f_commx_multiproc.py`](benchmarks/phase7f_commx_multiproc.py) → [`results/phase7f_commx_multiproc.json`](results/phase7f_commx_multiproc.json) |

![MTT S4000 原生 mp_22 路径追踪 1920x1080 256 SPP 实景渲染（无硬件光追核，3×S4000 380.4 ms / 3,574.4 MRays/s）](docs/assets/s4000_raytrace_1080p.png)

---

## v0.1.0 核心实测成果一览（8×MTT S4000 · `mp_22`）

| 领域 | 关键真机实测结论 | 复现脚本 & 原始数据 |
|---|---|---|
| **微架构 Roofline** | **24 MB L2 缓存**（峰值拷贝 **780.52 GB/s**）；GDDR6 **699.89 GB/s（91.1%）**；8192³ GEMM **BF16 77.35 / FP16 76.80 / FP32 16.14 TFLOPS**；捕获 TF32 不生效与 `torch._int_mm` 0.50 TOPS 回退陷阱 | [`phase1_roofline.py`](benchmarks/phase1_roofline.py), [`phase1_l2_and_int8.py`](benchmarks/phase1_l2_and_int8.py) |
| **启动悬崖 & 多流重叠** | Eager **16.5–18.2 µs → MUSA Graph 4.20 µs（3.96×）**，2,600 图零驱逐抖动；证实 **PCIe Gen5 DMA + GEMM 重叠 99.4%–100%**，而 **MCCL + 计算仅 0.5%–3.6%**（即使限 16/56 MPs） | [`phase1_launch_and_graph.py`](benchmarks/phase1_launch_and_graph.py), [`phase2_overlap.py`](benchmarks/phase2_overlap.py) |
| **vLLM-MUSA 多卡服务** | 修复 `block_size=16` **36.2× 崩塌**；36 层 `Qwen3-8B` TP=4 **1,148.3 out / 2,763.0 total tok/s**；`Qwen3-1.7B` TP=8 整机 8 卡 **2,252.9 out / 5,420.9 total tok/s** | [`phase3_vllm_benchmark.py`](benchmarks/phase3_vllm_benchmark.py) |
| **自研 P2P AllReduce & 融合核** | 单进程 P2P AllReduce 2/4/8 卡最高 **5.46× / 4.65× / 3.83×** vs MCCL；6 套基础核（3D Vision RoPE 5.28×、SwiGLU-Bwd 4.58×、Add+RMSNorm+INT8 4.52×、Add+RMSNorm 3.06×、TopK-Softmax 1.60×、SiLU+Mul 1.24×） | [`phase5c_p2p_car_vs_mccl.py`](benchmarks/phase5c_p2p_car_vs_mccl.py), [`phase4_fused_kernel_audit.py`](benchmarks/phase4_fused_kernel_audit.py) |
| **`musa_kvcacheio` & VMM/IPC** | 16K 前缀召回较 vLLM 冷预填充 TTFT **65.52×（2,856.7→43.6 ms）**，48 层 64K **21.28×（41.5 GB/s）**，5 卡全双工 100/100 零差异；原生 VMM **16 GiB 7.41 ms 休眠 / 28.99 ms 唤醒 / 0 图重捕获**；修复 MUSA 5.2 IPC 子切片偏移陷阱 | [`bench_kvcacheio.py`](benchmarks/bench_kvcacheio.py), [`bench_vmm_and_ipc.py`](benchmarks/bench_vmm_and_ipc.py) |

---

## 快速上手与一键复现

```bash
git clone https://github.com/lx6800/s4000-infra.git
cd s4000-infra
pip install --no-build-isolation --no-deps -e .

# 1. 一键全量 23 阶段复现（Roofline -> 融合核 -> KV 卸载 -> VMM/IPC -> Phase 7 -> Phase 8 全栈突破）
bash scripts/verify_all.sh

# 2. 单独运行 Phase 8 对标英伟达生态基准
python3 benchmarks/phase8a_adamw8bit.py            # 8-bit 块量化 AdamW (677.9 GB/s / 3.94x 省显存)
python3 benchmarks/phase8b_mla_and_ssm.py          # DeepSeek-V3 MLA (2.01x) + Mamba-2 SSM (89.5x)
python3 benchmarks/phase8c_grpo_ce.py              # 零物化 CE/GRPO+KL (7.89x / 省 11.59 GiB)
python3 benchmarks/phase8d_3dgs.py                 # 3D 高斯泼溅 1080p 光栅化 (343.5 FPS)
python3 benchmarks/phase8e_punica_sgmv.py          # Multi-LoRA Punica SGMV (450.59x)
python3 benchmarks/phase8f_hpc_suite.py            # 3D PDE Stencil (6.41x) + 131K 体 N-Body (3.09 TFLOPS)
python3 benchmarks/phase8g_qwen3_8b_spec_decode.py # 真机 Qwen3-8B N-gram + 1.7B Draft 投机解码
```

## 许可证

本项目采用 [Apache-2.0](LICENSE) 开源许可证。
