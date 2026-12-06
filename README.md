# s4000-infra

> **Status**: 🛠 WIP（适配中） — 对应 [CNGPU Infra 认领 Issue #2](https://github.com/cngpu/cngpu.github.io/issues/2)

面向 **8×摩尔线程 MTT S4000（`mp_22`，单卡 48 GiB / 整机 384 GiB）** 的大模型推理与底层生态全栈适配项目。

目标是以零侵入开源包（`pip install -e .` + `S4000_OPT_ENABLE=1`）形式，沉淀可复现的 `mp_22` 微架构与 MTLink 1.0 实测画像、vLLM-MUSA / SGLang 系统级修复、MUPTI 剖面驱动的 `mp_22` MUSA C++ 融合算子、PCIe KV Cache 卸载引擎、多卡通信 / EP8 混合路由以及硬件诊断与剖面工具（`doctor` / `profile`）。

## 硬件与软件环境

本项目的开发与实测基于以下 8×MTT S4000 真机环境：

- **GPU**：8 × 摩尔线程 MTT S4000（Physical，单卡 48 GiB / 49,152 MiB，整机 384 GiB 显存，PCIe x16，MPC Capable）
- **CPU & 内存**：120 vCPU Intel(R) Xeon(R) Gold 6430 / 800 GB RAM
- **操作系统**：Ubuntu 22.04（容器环境）
- **驱动与 SDK**：Driver `5.2.0-server` / `mthreads-gmi 2.4.2` / MUSA `5.2.0`
- **Python 与基础框架**：
  - Python `3.10`
  - `torch`: `2.11.0.post1`
  - `torch_musa`: `2.11.0.post1+b431668`
  - `vllm`: `0.29.1.dev0+g98dff2a.d20260924.musa`（editable 安装）
  - `vllm-omni`: `0.29.0rc2.dev2+g143c5b8c3.musa`

## 适配路线图（Roadmap）

### Phase 0：软件栈源码审计与基线冻结
- [ ] **全栈源码审计**：盘点 Driver、MUSA Toolkit、MCCL、`torch_musa`、`vllm-musa`、`sglang-musa` 及底层算子库，明确 `mp_22` 已有成熟算子与真实能力缺口。
- [ ] **统一评测基线**：选定 8×S4000（384 GiB）具代表性的真实权重 Dense / MoE 模型（如 Qwen2.5/Qwen3 32B/72B Dense、30B-A3B / Mixtral 级别 BF16/INT8 MoE），固化版本清单与自动化评测脚本。

### Phase 1：`mp_22` 微架构、访存与 MTLink 1.0 真实画像（Microbenchmark）
- [ ] **计算与缓存 Roofline**：实测 `mp_22` L2 缓存大小与带宽、GDDR6 实测有效带宽、L2 溢出拐点，以及 FP32 / TF32 / FP16 / BF16 / INT8 GEMM 的实测算力与 Ridge Point。
- [ ] **Kernel 启动悬崖测绘**：量化 Eager 与 MUSA Graph 回放的单算子发射延迟落差。
- [ ] **MTLink 1.0 互联与集合通信画像**：对比 P2P 与 MCCL AllReduce / AllGather / ReduceScatter / All-to-All 在 2/4/8 卡下的带宽与延迟曲线；测绘 `MusaJitCustomAllreduce`（CAR）与 MCCL 切换拐点及 `VLLM_MUSA_CUSTOM_AR_VECTOR_LOAD` 真实收益。
- [ ] **PCIe DMA 链路摸底**：实测 Pinned Host Memory 下 H2D / D2H 连续带宽与 `musaMemcpyBatchAsync` 小块离散传输退化曲线。

### Phase 2：S4000 多流计算-通信重叠硬件边界测绘
- [ ] **片外 PCIe DMA + 重计算重叠**：实测异步 H2D/D2H 拷贝与大 GEMM / Attention 并发的重叠率。
- [ ] **机内 MCCL + GEMM / Attention 重叠审计**：验证多流并发下 L2 争用 / SM 洪泛现象，实测 `set_num_sms` 与 MCCL channel 调参效果。
- [ ] **并发边界表**：沉淀 8×S4000 可复用的多流调度边界与 SM 互斥策略。

### Phase 3：8 卡真实模型 vLLM-MUSA 系统级杀手排查与治理
- [ ] **MUSA Graph 活跃句柄上限排查与预算器**：实测 `mp_22` 驱动/runtime 的 MUSA Graph 句柄上限，引入自适应几何分桶图预算器（`FULL_DECODE_ONLY` + 安全句柄上限估算）。
- [ ] **FX 图融合与隐藏 Bug 修复**：验证 `fuse_allreduce_rms` 等融合通道，修复元数据丢失崩溃与静默降级路径，并在 8 卡真实模型上完成 2×2 消融验证。
- [ ] **消除首次未缓存 Prefill JIT 悬崖**：提供分桶预热脚本与冷/热启动对比基准。

### Phase 4：MUPTI 剖面驱动的 `mp_22` 融合核与逐比特精度校验
- [ ] **8 卡真机 MUPTI 热点剖面**：拆解真实推理中 GEMM、Attention、通信与胶水算子的 GPU 时间占比。
- [ ] **手写 `mp_22` MUSA C++ 融合核**：面向 `mcc --offload-arch=mp_22` 编写高频胶水融合核（如 `silu_and_mul` + 量化、Add+RMSNorm+量化、`topk_softmax` / `grouped_topk` + `moe_align_block_size` 等）。
- [ ] **严格数值安全与逐比特审计**：关闭破坏精度的 `-ffast-math`，完成全量有限 BF16/FP16 遍历比对、8 卡真机前向字节对齐与端到端 A/B 基准。

### Phase 5：底层生态拼图补齐（KV 卸载引擎 + 多卡通信 / EP8 路由）
- [ ] **`musa_kvcacheio` PCIe KV 卸载引擎适配**：构建 GPU `uint4` Gather/Scatter 缓冲池 + 单次连续 PCIe DMA 卸载引擎并接入 vLLM `OffloadingHandler`，实测 16K/32K/64K 长上下文 TTFT 加速与多卡并发零串写。
- [ ] **8×S4000 多卡通信与 EP8 混合路由**：评估 MT-DeepEP / mtshmem 在 `mp_22` 上的适配与 MTLink 1.0 P2P 支持度，测绘 Decode/Prefill 延迟拐点。

### Phase 6：全栈底座、驱动陷阱对抗审计与零侵入工具包
- [ ] **诊断与剖面 CLI（`doctor` / `profile`）**：一键巡检 8 卡 S4000 硬件、驱动/MUSA/MCCL ABI、MTLink 1.0 拓扑、PCIe 速率、`/dev/shm`、VMM/RDMA 状态，并支持 PrivateUse1 MUPTI 剖面采集。
- [ ] **多卡/多进程驱动陷阱对抗审计**：核查并加固 MUSA IPC 子切片偏移丢失、跨卡缺失 `MusaDeviceGuard`、原生 VMM `sleep_mode` 支持度检测与降级保护。
- [ ] **扩展生态适配**：推进 SGLang `mp_22` HiCache 适配与常用 PyTorch 训练融合核验证。

## 快速上手（开发中）

当前仓库处于 `wip` 阶段，正在 8×MTT S4000 真机推进 Phase 0 / Phase 1 基线与微基准脚本。安装与一键复现命令将在首批真机基准合入后更新，并同步提交至 CNGPU Infra 申请 `verified` 点亮。

## 许可证

本项目采用 [Apache-2.0](LICENSE) 开源许可证。
