#!/usr/bin/env python3
"""Phase 4C Live End-to-End vLLM-MUSA A/B Test: S4000_OPT_ENABLE=0 vs S4000_OPT_ENABLE=1 on Qwen3-1.7B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-1.7B")
    parser.add_argument("--enable-opt", type=int, choices=[0, 1], required=True)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process so hook stats are directly observable
    os.environ["S4000_OPT_ENABLE"] = str(args.enable_opt)

    hook_installed = False
    if args.enable_opt == 1:
        from s4000_opt.vllm_hooks import install_vllm_hooks
        hook_installed = install_vllm_hooks()

    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        enforce_eager=True,
        block_size=32,
        gpu_memory_utilization=0.55,
        max_model_len=2048,
        max_num_seqs=64,
        trust_remote_code=True,
        attention_config={"backend": "FLASH_ATTN"},
    )
    init_sec = round(time.perf_counter() - t0, 2)

    # Greedy determinism check on 4 diverse prompts
    test_prompts = [
        "What is 17 * 23? Answer with just the number.",
        "Name the capital city of France in one word.",
        "Explain what L2 cache is in one concise sentence.",
        "Write a Python one-liner to reverse a list named arr.",
    ]
    greedy_outs = [
        o.outputs[0].text
        for o in llm.generate(test_prompts, SamplingParams(temperature=0.0, max_tokens=32))
    ]

    # Warmup
    bench_prompt = "Explain GPU memory hierarchy, warp scheduling, and tensor parallel communication. " * 4
    llm.generate([bench_prompt] * 2, SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))

    batches = []
    for bs in (1, 8, 32, 64):
        ts = time.perf_counter()
        outs = llm.generate([bench_prompt] * bs, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True))
        dt = time.perf_counter() - ts
        o_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        p_toks = sum(len(o.prompt_token_ids) for o in outs)
        row = {
            "batch_size": bs,
            "elapsed_sec": round(dt, 3),
            "output_tok_per_sec": round(o_toks / dt, 1),
            "total_tok_per_sec": round((p_toks + o_toks) / dt, 1),
        }
        batches.append(row)
        print(
            f"  [S4000_OPT_ENABLE={args.enable_opt}] BS={bs:2d} | dt={dt:5.2f}s "
            f"| out={row['output_tok_per_sec']:7.1f} tok/s | total={row['total_tok_per_sec']:7.1f} tok/s",
            flush=True,
        )

    hook_stats = {}
    if args.enable_opt == 1:
        from s4000_opt.vllm_hooks import get_hook_stats
        hook_stats = get_hook_stats()
        print("  Hook stats:", hook_stats, flush=True)

    del llm
    gc.collect()
    torch.musa.empty_cache()

    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "enable_opt": args.enable_opt,
        "hook_installed": hook_installed,
        "hook_stats": hook_stats,
        "init_sec": init_sec,
        "greedy_outputs": greedy_outs,
        "batches": batches,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
