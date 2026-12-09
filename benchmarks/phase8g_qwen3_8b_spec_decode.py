#!/usr/bin/env python3
"""Phase 8G: Real-Model vLLM-MUSA Qwen3-8B Speculative Decoding (N-gram k=3/5 + Draft 1.7B) & Prefix Cache on MTT S4000."""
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

    from vllm import LLM, SamplingParams

    target_model = "/root/autodl-tmp/models/Qwen3-8B"
    draft_model = "/root/autodl-tmp/models/Qwen3-1.7B"

    kwargs = dict(
        model=target_model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        block_size=32,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.75,
        enable_prefix_caching=True,
        attention_config={"backend": "FLASH_ATTN"},
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
        enforce_eager=False,
    )
    if mode == "ngram":
        kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": num_spec,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        }
    elif mode == "draft_model":
        kwargs["speculative_config"] = {
            "method": "draft_model",
            "model": draft_model,
            "num_speculative_tokens": num_spec,
        }

    print(f"[Phase 8G worker mode={mode} k={num_spec}] Initializing Qwen3-8B on MUSA_VISIBLE_DEVICES={gpu_vis}...")
    llm = LLM(**kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=256)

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
        + "```\nRewrite this exact function with full Python type hints, keep every line of math verbatim, "
        "and rename it to `fused_adaln_modulate_int8_ref`:\n```python\n"
    )
    prompt_json = (
        "Hardware profile for Moore Threads MTT S4000 (mp_22, 56 MPs, 24 MB L2 cache at 780.5 GB/s, "
        "48 GB GDDR6 at 699.9 GB/s, BF16 GEMM 77.35 TFLOPS, FP32 16.14 TFLOPS, PCIe Gen5 x16 DMA 56.2 GB/s, "
        "intra-MPB P2P 45.78 GB/s). Required vLLM-MUSA flags: block_size=32, FLASH_ATTN backend, "
        "VLLM_USE_DEEP_GEMM_E8M0=0.\n\n"
        "Convert the exact report above into a clean JSON object preserving all numbers verbatim:\n```json\n"
    )

    # Warmup
    _ = llm.generate([prompt_code], SamplingParams(temperature=0.0, max_tokens=32))

    # Prefix Cache Cold vs Warm TTFT test (~1,500-token shared prefix)
    long_prefix = (code_snippet + "\n") * 12
    pc_cold = long_prefix + "\nQuestion 1: What dtype is returned for q_int8? Answer in one sentence:\n"
    pc_warm = long_prefix + "\nQuestion 2: What clamp range is used for q_int8? Answer in one sentence:\n"
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=16)

    t0 = time.perf_counter()
    o_cold = llm.generate([pc_cold], sp_ttft)
    t_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    o_warm = llm.generate([pc_warm], sp_ttft)
    t_warm = time.perf_counter() - t0

    def run_set(prompts, label):
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        in_toks = sum(len(o.prompt_token_ids) for o in outs)
        return {
            "label": label,
            "batch_size": len(prompts),
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "latency_s": round(dt, 4),
            "out_tok_per_s": round(out_toks / dt, 2),
            "full_text_0": outs[0].outputs[0].text,
        }

    r_code = run_set([prompt_code], "code_edit_bs1")
    r_json = run_set([prompt_json], "struct_json_bs1")
    r_bs4 = run_set([prompt_code, prompt_json, prompt_code + " ", prompt_json + " "], "mixed_bs4")

    res = {
        "mode": mode,
        "num_speculative_tokens": num_spec,
        "model": "Qwen/Qwen3-8B",
        "prefix_cache": {
            "prompt_tokens": len(o_cold[0].prompt_token_ids),
            "cold_ms": round(t_cold * 1000.0, 2),
            "warm_ms": round(t_warm * 1000.0, 2),
            "prefix_hit_speedup": round(t_cold / t_warm, 2),
        },
        "code_edit_bs1": r_code,
        "struct_json_bs1": r_json,
        "mixed_bs4": r_bs4,
    }
    Path(out_json).write_text(json.dumps(res, indent=2))
    print(
        f"[Phase 8G DONE mode={mode} k={num_spec}] code_bs1={r_code['out_tok_per_s']} tok/s, "
        f"json_bs1={r_json['out_tok_per_s']} tok/s, bs4={r_bs4['out_tok_per_s']} tok/s, "
        f"prefix_cache={t_cold*1000:.1f}->{t_warm*1000:.1f} ms ({t_cold/t_warm:.2f}x)"
    )


def main() -> None:
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
        return

    gpu_vis = os.environ.get("MUSA_VISIBLE_DEVICES", "0")
    runs = [
        ("baseline", 0, "/tmp/p8g_base.json", True),
        ("ngram", 3, "/tmp/p8g_ngram3.json", True),
        ("ngram", 5, "/tmp/p8g_ngram5.json", True),
        ("draft_model", 3, "/tmp/p8g_draft3.json", False),
    ]
    collected = {}
    for mode, k, tmp_out, required in runs:
        cmd = [sys.executable, __file__, "--worker", mode, str(k), gpu_vis, tmp_out]
        p = subprocess.run(cmd)
        if p.returncode == 0 and Path(tmp_out).exists():
            collected[f"{mode}_k{k}"] = json.loads(Path(tmp_out).read_text())
        elif required:
            raise RuntimeError(f"Required worker {mode}_k{k} failed with rc={p.returncode}")
        else:
            print(f"[Phase 8G] Optional mode {mode}_k{k} skipped (rc={p.returncode})")

    base = collected["baseline_k0"]
    base_code_txt = base["code_edit_bs1"]["full_text_0"]
    base_json_txt = base["struct_json_bs1"]["full_text_0"]
    summary = []
    print(
        f"\n{'Mode':<16} | {'Code BS=1 tok/s':>16} | {'JSON BS=1 tok/s':>16} | "
        f"{'Mix BS=4 tok/s':>15} | {'ExactMatch':>10}"
    )
    print("-" * 86)
    for key, data in collected.items():
        sp_c = data["code_edit_bs1"]["out_tok_per_s"] / base["code_edit_bs1"]["out_tok_per_s"]
        sp_j = data["struct_json_bs1"]["out_tok_per_s"] / base["struct_json_bs1"]["out_tok_per_s"]
        sp_4 = data["mixed_bs4"]["out_tok_per_s"] / base["mixed_bs4"]["out_tok_per_s"]
        ex_c = data["code_edit_bs1"]["full_text_0"] == base_code_txt
        ex_j = data["struct_json_bs1"]["full_text_0"] == base_json_txt
        print(
            f"{key:<16} | {data['code_edit_bs1']['out_tok_per_s']:>8.1f} ({sp_c:>4.2f}x) | "
            f"{data['struct_json_bs1']['out_tok_per_s']:>8.1f} ({sp_j:>4.2f}x) | "
            f"{data['mixed_bs4']['out_tok_per_s']:>7.1f} ({sp_4:>4.2f}x) | {str(ex_c and ex_j):>10}"
        )
        for sub in ("code_edit_bs1", "struct_json_bs1", "mixed_bs4"):
            data[sub].pop("full_text_0", None)
        summary.append(
            {
                "config": key,
                "code_bs1_tps": data["code_edit_bs1"]["out_tok_per_s"],
                "code_bs1_speedup": round(sp_c, 2),
                "json_bs1_tps": data["struct_json_bs1"]["out_tok_per_s"],
                "json_bs1_speedup": round(sp_j, 2),
                "mix_bs4_tps": data["mixed_bs4"]["out_tok_per_s"],
                "mix_bs4_speedup": round(sp_4, 2),
                "greedy_exact_match": ex_c and ex_j,
            }
        )

    out_path = Path("results/phase8g_qwen3_8b_spec_decode.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8g_qwen3_8b_spec_decode",
        "model": "Qwen/Qwen3-8B",
        "dtype": "bfloat16",
        "tp": 1,
        "summary": summary,
        "runs": collected,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
