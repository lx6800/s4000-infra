# 8×MTT S4000 (`mp_22`) 实测硬件边界与驱动/框架陷阱排障手册

本文档记录所有在真实 **8×摩尔线程 MTT S4000（`mp_22`，Driver `5.2.0-server` / MUSA `5.2.0` / `torch_musa 2.11.0.post1` / `vllm 0.29.1.dev0.musa`）** 节点上实测复现的硬件边界、性能杀手与静默陷阱，以及经代码验证的 Workaround。

---

## 1. 生产级性能杀手（必避坑）

### 坑 1：`vllm-musa` 默认 `block_size=16` 导致 **36.2× 吞吐崩塌**
- **现象**：在 `Qwen/Qwen3-1.7B`（BF16，TP=1，`FLASH_ATTN`）上不传 `--block-size=32` 时，引擎初始化耗时 **56.6s**，BS=1 仅 **9.8 tok/s**，BS=8 崩塌至 **11.1 tok/s**（8×128 token 耗时 91.91s）。
- **根因**：S4000 `FLASH_ATTN` 后端针对 `block_size=32` 做了 LBNHC 布局适配，`block_size=16` 会触发极慢回退路径。
- **解法**：部署 vLLM 时必须显式传入 `--block-size=32` 与 `VLLM_USE_DEEP_GEMM_E8M0=0`（初始化降至 **10.8s**，BS=8 恢复至 **401.9 tok/s（36.2×）**，BS=64 达 **1,539.7 out / 3,704.9 total tok/s**）。

### 坑 2：`vllm 0.29.1.musa` + `triton 3.2.0` 下 `TRITON_ATTN` 直接编译崩溃
- **现象**：设置 `attention_config={"backend": "TRITON_ATTN"}` 会在 `vllm/v1/attention/ops/triton_unified_attention.py:86` 抛出：
  `TypeError: descriptor '__or__' requires a 'int' object but received a 'constexpr'`（因 `stride_ks_blk: int | None = None` 注解不被 Triton 3.2.0 AST 解析器接受）。
- **解法**：S4000 上统一使用 `attention_config={"backend": "FLASH_ATTN"}` + `block_size=32`。

### 坑 3：`torch._int_mm` 回退至 **0.50 TOPS** 标量核
- **现象**：在 `mp_22` 上调用 `torch._int_mm(a, b)` 跑 8192³ INT8 GEMM 耗时 **2,202 ms（仅 0.50 TOPS）**，比 BF16 GEMM（77.35 TFLOPS）慢 **150 倍**。
- **解法**：切勿在 S4000 上用 `torch._int_mm` 实现 W8A8 推理；开启 `VLLM_MUSA_INT8_MOE_GEMV=1` / `VLLM_MUSA_INT8_LINEAR_M1_GEMV=1`（`S4000_OPT_ENABLE=1` 已自动配置）并走 TileLang / muBLAS 算子路径。

### 坑 4：PyTorch 默认 TF32 开关在 `mp_22` 上不生效
- **现象**：设置 `torch.backends.mudnn.allow_tf32 = True` 与 `torch.set_float32_matmul_precision("high")` 后，8192³ 矩阵乘仍为 **15.90 TFLOPS**（与纯 FP32 `16.14 TFLOPS` 持平）。
- **解法**：S4000 推理与训练应显式使用 **BF16（77.35 TFLOPS）** 或 **FP16（76.80 TFLOPS）**，不要依赖 FP32 自动降级 TF32。

---

## 2. 静默数据错误与驱动陷阱（高危）

### 陷阱 5：MUSA 5.2 跨进程 IPC 子切片张量**静默丢失偏移**
- **复现**：在 GPU 4 上申请 16 MiB 张量（基址写 `111111`），取 `+4 MiB` 子切片（写 `777777`），直接调用 `musaIpcGetMemHandle(sub.data_ptr())` 在另一进程的 GPU 5 打开读取，读出的是 **`111111` 而非 `777777`**（静默读错基址，无任何报错！）。
- **解法**：使用 `s4000_opt.vmm.export_offset_safe_ipc(tensor)`——通过驱动 API `muMemGetAddressRange_v2(&base, &size, ptr)` 解析真实基址与字节偏移，对 `base` 导出 IPC handle 并在对端手动加回 `byte_offset`。经 GPU 4 → GPU 5 跨进程验证恢复 `777777`（0 字节差异）。

### 陷阱 6：`MCCL` + `torch_musa 2.11.0` 上 `float64` `ReduceOp.MAX` 静默返回 `1.0`
- **复现**：在 4 卡/8 卡 `mccl` 进程组中对 `dtype=torch.float64` 张量调用 `dist.all_reduce(t, op=dist.ReduceOp.MAX)`，输出会被静默覆写为 `1.0` 且不抛异常。
- **解法**：控制面标量归约改用 `dist.all_gather_object`（CPU）或 `float32` 张量并做结果断言。

### 陷阱 7：`muDNN v3400` 设备端 `Binary::Run EQ` 不支持 `UINT16`
- **复现**：对设备端 `tensor.view(torch.uint16)` 调用 `torch.equal` 会直接触发 `RuntimeError: BinaryCall MUDNN failed in: Run EqualTensor (Unsupported binary mode: EQ, UINT16)`。
- **解法**：逐比特比对 BF16/FP16 时，改为 `.view(torch.int16)` 或拷贝至 CPU 后 `.view(torch.uint16)` 比对。

---

## 3. S4000 (`mp_22`) 与 S5000 (`mp_31`) 核心架构边界对照

| 维度 | MTT S4000 (`mp_22`, 本机实测) | MTT S5000 (`mp_31`, 参考) | S4000 工程策略 |
|---|---|---|---|
| **计算精度** | BF16 77.35 / FP16 76.80 TFLOPS（无原生 FP8） | 原生 FP8 694.5 TFLOPS | 聚焦 BF16 + W8A8 INT8 融合核（`Add+RMSNorm+INT8` 4.52×） |
| **缓存与显存** | **24 MB L2**（780.5 GB/s） / 48 GiB GDDR6（700.0 GB/s） | 60 MB L2 / 80 GiB HBM（1,335 GB/s） | `M=4..128` 仅 35% 带宽，优先算子融合减 GDDR6 读写 |
| **机内互联** | 纯 PCIe：`MPB` 45.8 GB/s、`NODE` 31.4 GB/s（56/56 P2P） | 14× MTLink MT2（321 GB/s A2A） | TP=4 务必绑在同一交换域 `{0..3}` 或 `{4..7}` |
| **多流重叠铁律** | **PCIe DMA + GEMM = 99.4%–100%**；MCCL + GEMM = **1.8%–3.6%**（即使只占 16/56 MP 仍为 **0.5%**！） | SM 互斥（16+40 SM）可达成 +87.4% | **放弃 `mp_22` 计算-MCCL 多流重叠**，全力利用 PCIe Gen5 DMA 异步 KV 预取/卸载 |
| **MUSA Graph 句柄** | Driver 5.2.0 测至 **2,600 个 16-op 图无抖动**，但固定占 **+0.51 MiB/图** | ~1,900 图触发轮换抖动 | 用 `FULL_DECODE_ONLY` 几何分桶省 1.5+ GiB/卡显存，BS=1 提速 +16% |
| **原生 VMM `sleep_mode`** | **原生支持**（16 GiB 7.4 ms 休眠 / 29.0 ms 唤醒 / **0 重捕获**） | 原生支持 | 可直接支撑 RL Rollout / Training 共卡显存复用 |

### 坑 8：HuggingFace `transformers` Eager SDPA 在 `seq_len >= 8192` 下触发 `MUSA illegal memory access` 并锁死单卡上下文
- **现象**：直接用 HF `transformers` 在 MTT S4000 上跑 `Qwen3-1.7B` `seq_len=8192` 的 BF16 前向，会抛出 `RuntimeError: MUSA error: an illegal memory access was encountered`，且可能导致该卡（如 GPU 0）的驱动上下文在当前容器生命周期内挂死。
- **解法**：`seq_len >= 8192` 长上下文推理统一使用 **vLLM-MUSA `FLASH_ATTN` + `block_size=32`**（已在同卡稳定跑通 16K 冷预填充 `2,856.7 ms`），避免直接用 HF Eager SDPA 跑超长序列。

### 坑 9：`mp_22` 核函数中非 2 次幂 `int64` 除法导致 **10× 性能退化**（实测案例）
- **实测对照**：在手写 3D Vision RoPE（`D=80`, `half=40` 非 2 次幂）时，初版用 1D Grid 做 `idx % half` / `idx / half`（64 位除法/取模）导致 `N=16384` 下退化至 **0.54×**（反慢于 Eager）；重构为 **2D Grid `(num_tokens, num_heads)` + 1D Block `(half)` 零除法直映**后，立刻跃升至 **3.22×–5.28×**（`N=4096, H=16, D=128` 达 **5.28×**，较初版提速近 **10×**）。
- **结论**：编写 `mp_22` MUSA C++ 核时，务必用多维 Grid/Block 坐标替代任何循环内或线程索引中的非 2 次幂 `int64` 除法。

### 坑 10：切勿用 Python `ctypes` 钩子覆盖 `vllm_c` 已有 C++ 算子
- **实测对照**：`vllm-musa 0.29.1` 已内置 C++ `vllm_c` `fused_add_rms_norm`。实测通过 Python `ctypes` 拦截 16,856 次调用后，由于每层增加 Python/ctypes/stream 调度开销，BS=1 反而微降 `-11.4%`（BS=64 `-0.6%`）。
- **结论**：自研 `mp_22` 融合核应聚焦在框架缺失或未融合的高收益算子（`Add+RMSNorm+INT8` **4.52×**、`SwiGLU-Bwd` **4.58×**、`3D Vision RoPE` **5.28×**、`P2P AllReduce` **5.46×**、`musa_kvcacheio` **27.2×**）。
