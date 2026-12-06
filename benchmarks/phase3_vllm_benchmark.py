#!/usr/bin/env python3
"""Phase 3 Real-Model vLLM-MUSA Diagnostic & Benchmark on MTT S4000 (mp_22)."""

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
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--mode", choices=["eager", "graph_default", "graph_budgeted"], required=True)
    parser.add_argument("--backend", default="FLASH_ATTN", choices=["FLASH_ATTN", "TRITON_ATTN"])
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--batches", default="1,8,32,64")
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--gpu-mem-util", type=float, default=0.55)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"
    from vllm import LLM, SamplingParams

    enforce_eager = args.mode == "eager"
    comp_cfg = None
    if args.mode == "graph_default":
        comp_cfg = {"custom_ops": ["all"]}
    elif args.mode == "graph_budgeted":
        comp_cfg = {
            "custom_ops": ["all"],
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
        }

    kw = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        enforce_eager=enforce_eager,
        block_size=args.block_size,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=2048,
        max_num_seqs=64,
        trust_remote_code=True,
        attention_config={"backend": args.backend},
    )
    if comp_cfg is not None:
        kw["compilation_config"] = comp_cfg

    t0 = time.perf_counter()
    llm = LLM(**kw)
    init_sec = round(time.perf_counter() - t0, 2)

    # Sanity check
    sanity = llm.generate(
        ["What is 2 + 2? Reply with just the number."],
        SamplingParams(temperature=0.0, max_tokens=16),
    )[0].outputs[0].text.strip()

    # Warmup
    prompt = "Explain the architectural principles of GPU memory hierarchy, warp scheduling, and tensor parallel communication in large language model inference. " * 4
    llm.generate([prompt] * 2, SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))

    batch_sizes = [int(x) for x in args.batches.split(",")]
    rows = []
    for bs in batch_sizes:
        sp = SamplingParams(temperature=0.0, max_tokens=args.output_len, ignore_eos=True)
        ts = time.perf_counter()
        outs = llm.generate([prompt] * bs, sp)
        dt = time.perf_counter() - ts
        p_toks = sum(len(o.prompt_token_ids) for o in outs)
        o_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        row = {
            "batch_size": bs,
            "elapsed_sec": round(dt, 3),
            "prompt_tokens": p_toks,
            "output_tokens": o_toks,
            "output_tok_per_sec": round(o_toks / dt, 1),
            "total_tok_per_sec": round((p_toks + o_toks) / dt, 1),
        }
        rows.append(row)
        print(
            f"  [TP={args.tp} {args.mode} {args.backend} blk={args.block_size}] "
            f"init={init_sec}s | BS={bs:2d} | dt={dt:5.2f}s | out={row['output_tok_per_sec']:7.1f} tok/s "
            f"| total={row['total_tok_per_sec']:7.1f} tok/s",
            flush=True,
        )

    del llm
    gc.collect()
    torch.musa.empty_cache()

    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "tp_size": args.tp,
        "visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES", "all"),
        "mode": args.mode,
        "attention_backend": args.backend,
        "block_size": args.block_size,
        "init_and_capture_sec": init_sec,
        "sanity_check_reply": sanity,
        "batches": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
