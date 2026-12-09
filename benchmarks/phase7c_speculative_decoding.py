#!/usr/bin/env python3
"""Phase 7C: Real-Model vLLM-MUSA Speculative Decoding (N-gram k=3/5) + Prefix Cache A/B on MTT S4000."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_worker(mode: str, num_spec: int, gpu_vis: str, out_json: str) -> None:
    os.environ["MUSA_VISIBLE_DEVICES"] = gpu_vis
    os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    import torch
    import torch_musa  # noqa: F401
    from vllm import LLM, SamplingParams

    model_path = "/root/autodl-tmp/models/Qwen3-1.7B"
    tp = len(gpu_vis.split(","))

    # Calculate safe gpu_memory_utilization from actual free VRAM
    min_free_frac = 1.0
    for i in range(torch.musa.device_count()):
        free, total = torch.musa.mem_get_info(i)
        min_free_frac = min(min_free_frac, free / total)
    # Use explicit kv_cache_memory_bytes=350 MiB (~7000 tokens KV on Qwen3-1.7B TP=2) so
    # constrained GPUs (~3.2 GiB free) keep >500 MiB headroom for logits all_gather & MUSA Graphs!
    kv_bytes = 350 * 1024 * 1024
    print(f"[Phase 7C worker mode={mode} k={num_spec}] TP={tp}, min_free_frac={min_free_frac:.3f}, kv_bytes={kv_bytes // 1048576} MiB")

    kwargs = dict(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        block_size=32,
        max_model_len=1536,
        max_num_batched_tokens=1536,
        max_num_seqs=8,
        kv_cache_memory_bytes=kv_bytes,
        enable_prefix_caching=True,
        attention_config={"backend": "FLASH_ATTN"},
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]},
        enforce_eager=False,
    )
    if mode == "ngram":
        kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": num_spec,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        }

    llm = LLM(**kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=192)

    # Mix of code refactoring / structured repetition / technical editing prompts (real speculative workloads)
    code_snippet = (
        "def compute_layer_norm_and_quantize(x, shift, scale, eps=1e-6):\n"
        "    mean = x.mean(dim=-1, keepdim=True)\n"
        "    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)\n"
        "    norm = (x - mean) * torch.rsqrt(var + eps)\n"
        "    modulated = norm * (1.0 + scale) + shift\n"
        "    max_val = modulated.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)\n"
        "    row_scale = max_val / 127.0\n"
        "    q_int8 = torch.round(modulated / row_scale).clamp(-127, 127).to(torch.int8)\n"
        "    return q_int8, row_scale\n"
    )
    prompt_code = (
        "Here is a PyTorch function:\n```python\n"
        + code_snippet
        + "```\nRewrite this exact function with type annotations, docstring, and rename the function to "
        "`fused_adaln_modulate_int8_ref` while preserving every calculation step verbatim:\n"
    )
    prompt_summary = (
        "System architecture report for Moore Threads MTT S4000 (mp_22, 56 MPs, 24 MB L2 cache, 48 GB GDDR6, "
        "PCIe Gen5 x16 interconnect with 45.78 GB/s intra-MPB P2P bandwidth and 55.2 GB/s DMA throughput). "
        "Key software findings: vLLM-MUSA requires block_size=32 and FLASH_ATTN backend to avoid 36.2x throughput "
        "collapse; MUSA 5.2 IPC requires muMemGetAddressRange_v2 base+offset export; GDDR6 roofline reaches "
        "699.9 GB/s while BF16 GEMM reaches 77.35 TFLOPS.\n\n"
        "Repeat the key findings above as a clean structured JSON specification preserving all exact numbers:\n"
    )
    # Warmup
    _ = llm.generate([prompt_code], SamplingParams(temperature=0.0, max_tokens=32))

    # Benchmark BS=1 on both prompts (run 2x to measure steady-state with prefix cache warm)
    def run_set(prompts, label):
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        in_toks = sum(len(o.prompt_token_ids) for o in outs)
        texts = [o.outputs[0].text for o in outs]
        return {
            "label": label,
            "batch_size": len(prompts),
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "latency_s": round(dt, 4),
            "out_tok_per_s": round(out_toks / dt, 2),
            "sample_prefix": texts[0][:120],
            "full_text_0": texts[0],
        }

    # Prefix-cache cold vs warm test on a shared long prefix (~1050 tokens < 1536 max_model_len)
    long_prefix = (code_snippet + "\n") * 8
    pc_cold_prompt = long_prefix + "\nQuestion 1: What dtype does compute_layer_norm_and_quantize return? Answer briefly:\n"
    pc_warm_prompt = long_prefix + "\nQuestion 2: What clamp range is used for q_int8? Answer briefly:\n"
    sp_short = SamplingParams(temperature=0.0, max_tokens=16)

    t0 = time.perf_counter()
    o_cold = llm.generate([pc_cold_prompt], sp_short)
    t_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    o_warm = llm.generate([pc_warm_prompt], sp_short)
    t_warm = time.perf_counter() - t0

    r_code_bs1 = run_set([prompt_code], "code_edit_bs1")
    r_sum_bs1 = run_set([prompt_summary], "struct_json_bs1")
    r_mix_bs4 = run_set([prompt_code, prompt_summary, prompt_code + " ", prompt_summary + " "], "mixed_bs4")

    res = {
        "mode": mode,
        "num_speculative_tokens": num_spec,
        "tp": tp,
        "gpu_vis": gpu_vis,
        "kv_cache_memory_bytes": kv_bytes,
        "prefix_cache": {
            "prompt_tokens": len(o_cold[0].prompt_token_ids),
            "cold_latency_ms": round(t_cold * 1000.0, 2),
            "warm_latency_ms": round(t_warm * 1000.0, 2),
            "prefix_hit_speedup": round(t_cold / t_warm, 2),
        },
        "code_edit_bs1": r_code_bs1,
        "struct_json_bs1": r_sum_bs1,
        "mixed_bs4": r_mix_bs4,
    }
    Path(out_json).write_text(json.dumps(res, indent=2))
    print(
        f"[Phase 7C DONE mode={mode} k={num_spec}] code_bs1={r_code_bs1['out_tok_per_s']} tok/s, "
        f"json_bs1={r_sum_bs1['out_tok_per_s']} tok/s, bs4={r_mix_bs4['out_tok_per_s']} tok/s, "
        f"prefix_cache={t_cold*1000:.1f}->{t_warm*1000:.1f} ms ({t_cold/t_warm:.2f}x)"
    )


def main() -> None:
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
        return

    import torch
    import torch_musa  # noqa: F401

    # Pick top 2 GPUs by free VRAM (so Qwen3-1.7B TP=2 fits cleanly with ~1.7 GiB weights/card)
    gpus = []
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        gpus.append((free, i))
    gpus.sort(reverse=True)
    gpu_vis = f"{gpus[0][1]},{gpus[1][1]}" if len(gpus) >= 2 and gpus[1][0] > 2.5 * 1024**3 else str(gpus[0][1])
    print(f"[Phase 7C] Orchestrating real Qwen3-1.7B vLLM-MUSA Speculative Decoding on GPUs={gpu_vis}")

    runs = [
        ("baseline", 0, "/tmp/p7c_base.json"),
        ("ngram", 3, "/tmp/p7c_ngram3.json"),
        ("ngram", 5, "/tmp/p7c_ngram5.json"),
    ]
    collected = {}
    for mode, k, tmp_out in runs:
        cmd = [sys.executable, __file__, "--worker", mode, str(k), gpu_vis, tmp_out]
        subprocess.run(cmd, check=True)
        collected[f"{mode}_k{k}"] = json.loads(Path(tmp_out).read_text())

    base = collected["baseline_k0"]
    summary = []
    print(
        f"\n{'Mode':<14} | {'Code BS=1 tok/s':>15} | {'JSON BS=1 tok/s':>15} | "
        f"{'Mix BS=4 tok/s':>14} | {'Exact Match':>11}"
    )
    print("-" * 80)
    for key, data in collected.items():
        sp_code = data["code_edit_bs1"]["out_tok_per_s"] / base["code_edit_bs1"]["out_tok_per_s"]
        sp_json = data["struct_json_bs1"]["out_tok_per_s"] / base["struct_json_bs1"]["out_tok_per_s"]
        sp_bs4 = data["mixed_bs4"]["out_tok_per_s"] / base["mixed_bs4"]["out_tok_per_s"]
        exact_code = data["code_edit_bs1"]["full_text_0"] == base["code_edit_bs1"]["full_text_0"]
        exact_json = data["struct_json_bs1"]["full_text_0"] == base["struct_json_bs1"]["full_text_0"]
        print(
            f"{key:<14} | {data['code_edit_bs1']['out_tok_per_s']:>8.1f} ({sp_code:>4.2f}x) | "
            f"{data['struct_json_bs1']['out_tok_per_s']:>8.1f} ({sp_json:>4.2f}x) | "
            f"{data['mixed_bs4']['out_tok_per_s']:>7.1f} ({sp_bs4:>4.2f}x) | "
            f"{str(exact_code and exact_json):>11}"
        )
        # Strip verbose full_text before saving JSON
        for k_sub in ("code_edit_bs1", "struct_json_bs1", "mixed_bs4"):
            data[k_sub].pop("full_text_0", None)
        summary.append(
            {
                "config": key,
                "code_bs1_tps": data["code_edit_bs1"]["out_tok_per_s"],
                "code_bs1_speedup": round(sp_code, 2),
                "json_bs1_tps": data["struct_json_bs1"]["out_tok_per_s"],
                "json_bs1_speedup": round(sp_json, 2),
                "mix_bs4_tps": data["mixed_bs4"]["out_tok_per_s"],
                "mix_bs4_speedup": round(sp_bs4, 2),
                "greedy_exact_match": exact_code and exact_json,
            }
        )

    out_path = Path("results/phase7c_speculative_decoding.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7c_speculative_decoding",
        "model": "Qwen/Qwen3-1.7B",
        "dtype": "bfloat16",
        "gpu_vis": gpu_vis,
        "summary": summary,
        "runs": collected,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
