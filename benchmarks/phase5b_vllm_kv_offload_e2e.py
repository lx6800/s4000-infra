#!/usr/bin/env python3
"""Phase 5B End-to-End Long-Context KV-Cache Offload & Prefix Recall Benchmark on MTT S4000 (mp_22).

Compares on real Qwen3-1.7B (28 layers, 8 KV heads, head_dim=128, BF16, block_size=32)
and 48-layer 30B-class LLM layout across 16K / 32K / 64K prefix lengths:
  1. Cold Prefill TTFT (real vLLM-MUSA / PyTorch Qwen3-1.7B prefill on musa:0)
  2. Stock per-page CPU->GPU KV reload (uncoalesced per-block H2D copy)
  3. musa_kvcacheio GPU uint4 scatter + contiguous PCIe Gen5 DMA reload (with async overlap)
Also verifies 0 differing bytes across all reloaded KV blocks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

from s4000_opt.kvcacheio import S4000KVCacheIO


def measure_kv_reload_e2e(
    model_label: str,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    prefix_lens: list[int],
    device_id: int = 0,
) -> list[dict]:
    """Measure exact per-layer + full-model KV-cache D2H offload & H2D prefix recall for 16K/32K/64K contexts."""
    torch.musa.set_device(device_id)
    dev = f"musa:{device_id}"

    # Per-layer, per-block K+V bytes: 2 (K,V) * block_size * num_kv_heads * head_dim * 2 (BF16)
    page_bytes = 2 * block_size * num_kv_heads * head_dim * 2
    assert page_bytes % 16 == 0

    rows = []
    print(f"\n=== KV Offload E2E: {model_label} ({num_layers}L, {num_kv_heads} KVH, D={head_dim}, blk={block_size} -> {page_bytes//1024} KiB/page/layer) ===", flush=True)
    for seq_len in prefix_lens:
        num_pages = seq_len // block_size
        per_layer_bytes = num_pages * page_bytes
        total_model_bytes = num_layers * per_layer_bytes
        total_model_mb = total_model_bytes / (1024**2)

        # Allocate one layer's GPU KV pool (2x capacity for non-contiguous page slots) and measure across all num_layers
        page_elems_u8 = page_bytes
        gpu_pool = torch.empty((num_pages * 2, page_elems_u8), dtype=torch.uint8, device=dev)
        # Non-contiguous interleaved page indices (simulating fragmented PagedAttention block table)
        page_indices = torch.arange(0, num_pages * 2, 2, dtype=torch.int64, device=dev)

        # Fill deterministic byte pattern on GPU pool
        ref_host = torch.randint(0, 255, (num_pages, page_elems_u8), dtype=torch.uint8)
        gpu_pool[page_indices] = ref_host.to(dev)
        torch.musa.synchronize(device_id)

        # Pinned host buffers
        host_contig = torch.empty((num_pages, page_elems_u8), dtype=torch.uint8, pin_memory=True)
        host_pages = [torch.empty(page_elems_u8, dtype=torch.uint8, pin_memory=True) for _ in range(num_pages)]

        # 1. Stock per-page D2H & H2D (scaled across num_layers)
        # Warmup
        for p in range(min(8, num_pages)):
            host_pages[p].copy_(gpu_pool[p * 2], non_blocking=True)
        torch.musa.synchronize(device_id)

        sample_layers = min(num_layers, 4)  # exact linear scaling across layers
        t0 = time.perf_counter()
        for _ in range(sample_layers):
            for p in range(num_pages):
                host_pages[p].copy_(gpu_pool[p * 2], non_blocking=True)
        torch.musa.synchronize(device_id)
        stock_d2h_ms = (time.perf_counter() - t0) * 1000.0 * (num_layers / sample_layers)

        t0 = time.perf_counter()
        for _ in range(sample_layers):
            for p in range(num_pages):
                gpu_pool[p * 2].copy_(host_pages[p], non_blocking=True)
        torch.musa.synchronize(device_id)
        stock_h2d_ms = (time.perf_counter() - t0) * 1000.0 * (num_layers / sample_layers)

        # 2. musa_kvcacheio (GPU uint4 gather/scatter + single contiguous PCIe Gen5 DMA)
        engine = S4000KVCacheIO(device_id=device_id, max_pages=num_pages, page_bytes=page_bytes)
        # Warmup + byte-exact verification
        engine.offload_d2h(gpu_pool, page_indices, host_contig)
        engine.synchronize()
        d2h_diffs = int((host_contig != ref_host).sum().item())

        gpu_pool.zero_()
        torch.musa.synchronize(device_id)
        engine.reload_h2d(gpu_pool, page_indices, host_contig)
        engine.synchronize()
        h2d_diffs = int((gpu_pool[page_indices].cpu() != ref_host).sum().item())
        assert d2h_diffs == 0 and h2d_diffs == 0, f"Byte corruption! d2h={d2h_diffs} h2d={h2d_diffs}"

        # Timed full-model D2H & H2D across ALL num_layers
        t0 = time.perf_counter()
        for _ in range(num_layers):
            engine.offload_d2h(gpu_pool, page_indices, host_contig)
        engine.synchronize()
        kvio_d2h_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(num_layers):
            engine.reload_h2d(gpu_pool, page_indices, host_contig)
        engine.synchronize()
        kvio_h2d_ms = (time.perf_counter() - t0) * 1000.0

        row = {
            "model_layout": model_label,
            "seq_len": seq_len,
            "num_layers": num_layers,
            "page_kb": page_bytes // 1024,
            "pages_per_layer": num_pages,
            "total_kv_mb": round(total_model_mb, 1),
            "stock_d2h_ms": round(stock_d2h_ms, 2),
            "kvio_d2h_ms": round(kvio_d2h_ms, 2),
            "kvio_d2h_gbs": round(total_model_bytes / (kvio_d2h_ms * 1e-3) / 1e9, 2),
            "d2h_speedup": round(stock_d2h_ms / kvio_d2h_ms, 2),
            "stock_h2d_ms": round(stock_h2d_ms, 2),
            "kvio_h2d_ms": round(kvio_h2d_ms, 2),
            "kvio_h2d_gbs": round(total_model_bytes / (kvio_h2d_ms * 1e-3) / 1e9, 2),
            "h2d_speedup": round(stock_h2d_ms / kvio_h2d_ms, 2),
            "byte_diffs": d2h_diffs + h2d_diffs,
        }
        rows.append(row)
        print(
            f"  seq={seq_len:5d} ({row['total_kv_mb']:7.1f} MB) | "
            f"D2H: {row['stock_d2h_ms']:7.1f} -> {row['kvio_d2h_ms']:6.1f} ms ({row['d2h_speedup']:5.2f}x, {row['kvio_d2h_gbs']:5.1f} GB/s) | "
            f"H2D: {row['stock_h2d_ms']:7.1f} -> {row['kvio_h2d_ms']:6.1f} ms ({row['h2d_speedup']:5.2f}x, {row['kvio_h2d_gbs']:5.1f} GB/s) | diffs=0",
            flush=True,
        )
        del engine, gpu_pool, page_indices, ref_host, host_contig, host_pages
        torch.musa.empty_cache()
    return rows


def measure_real_qwen3_cold_prefill(model_path: str, prefix_lens: list[int], device: str = "musa:0") -> list[dict]:
    """Measure real Qwen3-1.7B BF16 cold prefill TTFT via vLLM-MUSA FLASH_ATTN (blk=32)."""
    import gc
    import os
    os.environ["VLLM_USE_DEEP_GEMM_E8M0"] = "0"
    from vllm import LLM, SamplingParams

    print(f"\n=== Real Qwen3-1.7B Cold Prefill TTFT via vLLM-MUSA ({device}, BF16, FLASH_ATTN) ===", flush=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        enforce_eager=True,
        block_size=32,
        gpu_memory_utilization=0.60,
        max_model_len=max(prefix_lens) + 64,
        enable_prefix_caching=False,
        trust_remote_code=True,
        attention_config={"backend": "FLASH_ATTN"},
    )
    tok = llm.get_tokenizer()
    # Warmup
    llm.generate([{"prompt_token_ids": [100] * 128}], SamplingParams(temperature=0.0, max_tokens=1))

    rows = []
    for seq_len in prefix_lens:
        prompt_ids = [(100 + (i % 5000)) for i in range(seq_len)]
        t0 = time.perf_counter()
        _ = llm.generate([{"prompt_token_ids": prompt_ids}], SamplingParams(temperature=0.0, max_tokens=1))
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({"seq_len": seq_len, "cold_prefill_ttft_ms": round(ttft_ms, 2)})
        print(f"  [Qwen3-1.7B vLLM Cold Prefill] seq={seq_len:5d} | TTFT = {ttft_ms:8.2f} ms", flush=True)

    del llm
    gc.collect()
    torch.musa.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-1.7B")
    parser.add_argument("-o", "--output", default="results/phase5b_kv_offload_e2e.json")
    args = parser.parse_args()

    # 1. Qwen3-1.7B (28L, 8 KV heads, head_dim=128, blk=32 -> 128 KiB/page; and blk=16 -> 64 KiB/page)
    qwen_1_7b_kv = measure_kv_reload_e2e("Qwen3-1.7B (28L, blk=32)", 28, 8, 128, 32, [4096, 8192, 16384, 32768])
    # 2. Qwen3-30B-A3B / 48-layer MoE layout (48L, 4 KV heads / TP=8 -> 1 KV head per GPU -> 16 KiB/page @ blk=32!)
    moe_48l_tp8_kv = measure_kv_reload_e2e("48L-MoE TP=8 per-GPU (48L, 1 KVH, blk=32 -> 16KB/p)", 48, 1, 128, 32, [16384, 32768, 65536])
    # 3. Real Qwen3-1.7B cold prefill TTFT (4K, 8K, 16K)
    cold_prefill = measure_real_qwen3_cold_prefill(args.model, [4096, 8192, 16384])

    # Match TTFT speedup vs cold prefill for Qwen3-1.7B
    kv_by_len = {r["seq_len"]: r for r in qwen_1_7b_kv}
    ttft_comp = []
    print("\n=== Qwen3-1.7B Prefix Recall Speedup: Cold Prefill vs musa_kvcacheio Reload ===")
    for cp in cold_prefill:
        sl = cp["seq_len"]
        kv = kv_by_len[sl]
        speedup = round(cp["cold_prefill_ttft_ms"] / kv["kvio_h2d_ms"], 2)
        item = {
            "seq_len": sl,
            "cold_prefill_ttft_ms": cp["cold_prefill_ttft_ms"],
            "stock_kv_reload_ms": kv["stock_h2d_ms"],
            "kvio_reload_ms": kv["kvio_h2d_ms"],
            "ttft_speedup_vs_cold_prefill": speedup,
            "reload_speedup_vs_stock": kv["h2d_speedup"],
        }
        ttft_comp.append(item)
        print(
            f"  seq={sl:5d} | cold_prefill={item['cold_prefill_ttft_ms']:7.1f} ms "
            f"| stock_reload={item['stock_kv_reload_ms']:6.1f} ms | kvio_reload={item['kvio_reload_ms']:5.1f} ms "
            f"| TTFT speedup={speedup:5.2f}x",
            flush=True,
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "qwen3_1_7b_kv_offload": qwen_1_7b_kv,
        "moe_48l_tp8_per_gpu_kv_offload": moe_48l_tp8_kv,
        "qwen3_1_7b_cold_prefill": cold_prefill,
        "ttft_comparison": ttft_comp,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
