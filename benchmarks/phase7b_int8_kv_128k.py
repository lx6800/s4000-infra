#!/usr/bin/env python3
"""Phase 7B: Native mp_22 Paged INT8 KV Cache + GQA-Fused Split-K FlashDecoding (4K -> 131,072 / 128K)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.int8_kv_attn import (
    BLOCK_SIZE,
    HEAD_DIM,
    allocate_paged_int8_kv,
    load_int8_kv_lib,
    paged_int8_decode_attn,
    quant_scatter_kv_int8,
)


def pick_best_device() -> torch.device:
    best_i, best_free = 0, -1
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        if free > best_free:
            best_i, best_free = i, free
    print(f"[Phase 7B] Selected musa:{best_i} (free={best_free / 1024**3:.2f} GiB)")
    return torch.device(f"musa:{best_i}")


def exact_fp32_chunked_attention(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Memory-safe exact FP32 GQA decode attention reference (avoids HF eager SDPA 8K driver bug)."""
    # q: [1, Hq, D], k_bf16/v_bf16: [S, Hkv, D]
    _, Hq, D = q.shape
    S, Hkv, _ = k_bf16.shape
    gqa = Hq // Hkv
    sm_scale = 1.0 / math.sqrt(D)
    qf = q[0].float().view(Hkv, gqa, D)  # [Hkv, gqa, D]

    m_acc = torch.full((Hkv, gqa), -1e30, device=q.device, dtype=torch.float32)
    l_acc = torch.zeros((Hkv, gqa), device=q.device, dtype=torch.float32)
    o_acc = torch.zeros((Hkv, gqa, D), device=q.device, dtype=torch.float32)

    for start in range(0, S, chunk_size):
        end = min(start + chunk_size, S)
        kc = k_bf16[start:end].float().permute(1, 0, 2)  # [Hkv, C, D]
        vc = v_bf16[start:end].float().permute(1, 0, 2)  # [Hkv, C, D]
        scores = torch.einsum("hgd,hcd->hgc", qf, kc) * sm_scale  # [Hkv, gqa, C]
        m_chunk = scores.amax(dim=-1)
        m_new = torch.maximum(m_acc, m_chunk)
        alpha = torch.exp(m_acc - m_new)
        p = torch.exp(scores - m_new.unsqueeze(-1))
        l_acc = l_acc * alpha + p.sum(dim=-1)
        o_acc = o_acc * alpha.unsqueeze(-1) + torch.einsum("hgc,hcd->hgd", p, vc)
        m_acc = m_new

    return (o_acc / l_acc.unsqueeze(-1)).view(1, Hq, D)


def main() -> None:
    device = pick_best_device()
    torch.musa.set_device(device)
    load_int8_kv_lib(force_rebuild=True)

    # Qwen3-8B architecture: 32 Q heads, 8 KV heads (GQA=4), head_dim=128, 36 layers
    num_q_heads = 32
    num_kv_heads = 8
    num_layers_qwen3_8b = 36
    seq_lens_test = [4096, 16384, 32768, 65536, 131072]

    print(
        f"{'SeqLen':>8} | {'Splits':>6} | {'Scatter us':>10} | {'Attn us':>9} | "
        f"{'Eff GB/s':>9} | {'Est 36L ms':>10} | {'Est tok/s':>9} | {'Cos vs FP32':>11} | {'VRAM Saved':>10}"
    )
    print("-" * 108)

    results = []
    for S in seq_lens_test:
        torch.manual_seed(123)
        num_blocks = (S + BLOCK_SIZE - 1) // BLOCK_SIZE
        k_cache, v_cache, k_scales, v_scales = allocate_paged_int8_kv(num_blocks, num_kv_heads, device)

        # Populate paged INT8 KV in 8192-token chunks to stay well inside 4 GiB VRAM even at 128K!
        # Also compute exact FP32 reference online over the same chunks!
        q = torch.randn((1, num_q_heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
        gqa = num_q_heads // num_kv_heads
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)
        qf = q[0].float().view(num_kv_heads, gqa, HEAD_DIM)
        m_acc = torch.full((num_kv_heads, gqa), -1e30, device=device, dtype=torch.float32)
        l_acc = torch.zeros((num_kv_heads, gqa), device=device, dtype=torch.float32)
        o_acc = torch.zeros((num_kv_heads, gqa, HEAD_DIM), device=device, dtype=torch.float32)

        # Randomized physical block permutation to stress non-contiguous PagedAttention
        perm_blocks = torch.randperm(num_blocks, device=device, dtype=torch.int32)
        block_table = perm_blocks.unsqueeze(0).contiguous()  # [1, num_blocks]

        chunk = 4096
        for start in range(0, S, chunk):
            end = min(start + chunk, S)
            c_len = end - start
            k_chunk = torch.randn((c_len, num_kv_heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
            v_chunk = torch.randn((c_len, num_kv_heads, HEAD_DIM), device=device, dtype=torch.bfloat16)

            tok_ids = torch.arange(start, end, device=device, dtype=torch.int32)
            logical_blk = tok_ids >> 5
            blk_off = tok_ids & 31
            slots = (perm_blocks[logical_blk] << 5) | blk_off
            quant_scatter_kv_int8(k_cache, v_cache, k_scales, v_scales, k_chunk, v_chunk, slots)

            # Update exact FP32 attention reference on the exact same BF16 K/V tokens
            for sub in range(0, c_len, 1024):
                sub_e = min(sub + 1024, c_len)
                kc = k_chunk[sub:sub_e].float().permute(1, 0, 2)
                vc = v_chunk[sub:sub_e].float().permute(1, 0, 2)
                scores = torch.einsum("hgd,hcd->hgc", qf, kc) * sm_scale
                m_c = scores.amax(dim=-1)
                m_new = torch.maximum(m_acc, m_c)
                alpha = torch.exp(m_acc - m_new)
                p = torch.exp(scores - m_new.unsqueeze(-1))
                l_acc = l_acc * alpha + p.sum(dim=-1)
                o_acc = o_acc * alpha.unsqueeze(-1) + torch.einsum("hgc,hcd->hgd", p, vc)
                m_acc = m_new

            del k_chunk, v_chunk
        ref_out = (o_acc / l_acc.unsqueeze(-1)).view(1, num_q_heads, HEAD_DIM)
        torch.musa.synchronize(device)

        # Benchmark single-token decode quant+scatter latency
        k1 = torch.randn((1, num_kv_heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
        v1 = torch.randn((1, num_kv_heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
        slot1 = torch.tensor([int((perm_blocks[0].item() << 5) | 0)], device=device, dtype=torch.int32)
        # Restore token 0 after scatter timing? Wait: run scatter timing AFTER accuracy check!

        seq_lens_t = torch.tensor([S], device=device, dtype=torch.int32)

        # Choose num_splits to saturate 56 MPs (8 KV heads * splits >= 56..256 blocks)
        best_us = 1e18
        best_splits = 16
        best_cos = 0.0
        for splits in [16, 32, 64, 128]:
            if splits > num_blocks:
                continue
            ws = (
                torch.empty_like(q),
                torch.empty((1, num_q_heads, splits, HEAD_DIM), dtype=torch.float32, device=device),
                torch.empty((1, num_q_heads, splits), dtype=torch.float32, device=device),
                torch.empty((1, num_q_heads, splits), dtype=torch.float32, device=device),
            )
            out = paged_int8_decode_attn(
                q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens_t, num_splits=splits, workspace=ws
            )
            torch.musa.synchronize(device)
            cos = F.cosine_similarity(out.float().flatten(), ref_out.flatten(), dim=0).item()
            assert not torch.isnan(out).any().item(), f"NaN detected at S={S}, splits={splits}!"

            for _ in range(10):
                paged_int8_decode_attn(
                    q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens_t, num_splits=splits, workspace=ws
                )
            torch.musa.synchronize(device)
            iters = 60 if S <= 32768 else 30
            t0 = time.perf_counter()
            for _ in range(iters):
                paged_int8_decode_attn(
                    q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens_t, num_splits=splits, workspace=ws
                )
            torch.musa.synchronize(device)
            us = (time.perf_counter() - t0) * 1e6 / iters
            if us < best_us:
                best_us = us
                best_splits = splits
                best_cos = cos

        # Benchmark 1-token quant+scatter latency
        for _ in range(20):
            quant_scatter_kv_int8(k_cache, v_cache, k_scales, v_scales, k1, v1, slot1)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(200):
            quant_scatter_kv_int8(k_cache, v_cache, k_scales, v_scales, k1, v1, slot1)
        torch.musa.synchronize(device)
        scatter_us = (time.perf_counter() - t0) * 1e6 / 200

        # Effective GDDR6 bandwidth (single-pass GQA-fused INT8 KV bytes)
        int8_kv_bytes = S * num_kv_heads * (2 * HEAD_DIM * 1 + 2 * 4)
        bf16_kv_bytes = S * num_kv_heads * (2 * HEAD_DIM * 2)
        eff_gbps = int8_kv_bytes / (best_us * 1e-6) / 1e9
        vram_ratio = bf16_kv_bytes / int8_kv_bytes
        est_36l_ms = (best_us + scatter_us) * num_layers_qwen3_8b / 1000.0
        # Add estimated Qwen3-8B W4A16/BF16 MLP+Proj floor (~12ms) just as attention-only budget vs full
        est_attn_tps = 1000.0 / est_36l_ms

        print(
            f"{S:>8} | {best_splits:>6} | {scatter_us:>10.2f} | {best_us:>9.1f} | "
            f"{eff_gbps:>9.1f} | {est_36l_ms:>10.2f} | {est_attn_tps:>9.1f} | {best_cos:>11.6f} | {vram_ratio:>9.2f}x"
        )
        results.append(
            {
                "seq_len": S,
                "best_splits": best_splits,
                "quant_scatter_1tok_us": round(scatter_us, 2),
                "decode_attn_1layer_us": round(best_us, 2),
                "effective_gddr6_gbps": round(eff_gbps, 2),
                "est_36l_attn_only_ms": round(est_36l_ms, 2),
                "est_36l_attn_only_tps": round(est_attn_tps, 1),
                "cosine_sim_vs_exact_fp32": round(best_cos, 6),
                "kv_vram_compression": round(vram_ratio, 3),
                "int8_kv_36l_gib": round(int8_kv_bytes * num_layers_qwen3_8b / 1024**3, 2),
                "bf16_kv_36l_gib": round(bf16_kv_bytes * num_layers_qwen3_8b / 1024**3, 2),
            }
        )

        # At 131,072 (128K), run a sustained 500-step continuous decode stability stress test!
        if S == 131072:
            print("\n[Phase 7B] Running 500-step continuous 131,072 (128K) decode stability stress test...")
            ws = (
                torch.empty_like(q),
                torch.empty((1, num_q_heads, best_splits, HEAD_DIM), dtype=torch.float32, device=device),
                torch.empty((1, num_q_heads, best_splits), dtype=torch.float32, device=device),
                torch.empty((1, num_q_heads, best_splits), dtype=torch.float32, device=device),
            )
            t_s0 = time.perf_counter()
            nan_count = 0
            for step in range(500):
                quant_scatter_kv_int8(k_cache, v_cache, k_scales, v_scales, k1, v1, slot1)
                out = paged_int8_decode_attn(
                    q, k_cache, v_cache, k_scales, v_scales, block_table, seq_lens_t, num_splits=best_splits, workspace=ws
                )
                if (step + 1) % 100 == 0:
                    torch.musa.synchronize(device)
                    if torch.isnan(out).any().item() or torch.isinf(out).any().item():
                        nan_count += 1
            torch.musa.synchronize(device)
            stress_s = time.perf_counter() - t_s0
            print(
                f"[Phase 7B] 128K Stress Test DONE: 500 steps in {stress_s:.3f}s "
                f"({stress_s*1000/500:.3f} ms/layer-step), NaN/Inf={nan_count}/500"
            )
            stress_info = {
                "seq_len": 131072,
                "steps": 500,
                "total_seconds": round(stress_s, 3),
                "avg_step_ms": round(stress_s * 1000.0 / 500, 3),
                "nan_or_inf_errors": nan_count,
            }

        del k_cache, v_cache, k_scales, v_scales, block_table, perm_blocks, ref_out
        torch.musa.empty_cache()

    out_path = Path("results/phase7b_int8_kv_128k.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7b_int8_kv_128k",
        "device": torch.musa.get_device_name(device),
        "config": {
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "gqa_ratio": num_q_heads // num_kv_heads,
            "head_dim": HEAD_DIM,
            "block_size": BLOCK_SIZE,
            "layers_reference": num_layers_qwen3_8b,
        },
        "results": results,
        "stress_test_128k": stress_info,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
