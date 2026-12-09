#!/usr/bin/env python3
"""Phase 7C: Native mp_22 Fused Speculative / MTP Verification Kernel Benchmark (Qwen3 V=151,936)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.spec_verify import load_spec_verify_lib, spec_greedy_verify, spec_rejection_verify


def pick_best_device() -> torch.device:
    best_i, best_free = 0, -1
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        if free > best_free:
            best_i, best_free = i, free
    print(f"[Phase 7C] Selected musa:{best_i} (free={best_free / 1024**3:.2f} GiB)")
    return torch.device(f"musa:{best_i}")


def eager_greedy_verify(target_logits: torch.Tensor, draft_ids: torch.Tensor):
    B, Kp1, _ = target_logits.shape
    K = Kp1 - 1
    preds = target_logits.argmax(dim=-1).to(torch.int32)
    matches = (preds[:, :K] == draft_ids).to(torch.int32)
    cum = torch.cumprod(matches, dim=-1)
    num_acc = cum.sum(dim=-1)
    out = torch.full((B, Kp1), -1, dtype=torch.int32, device=target_logits.device)
    arange_k = torch.arange(K, device=target_logits.device).unsqueeze(0)
    out[:, :K] = torch.where(cum.bool(), draft_ids, out[:, :K])
    row_idx = torch.arange(B, device=target_logits.device)
    out[row_idx, num_acc] = preds[row_idx, num_acc]
    return out, num_acc


def eager_rejection_verify(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    uniform_rand: torch.Tensor,
    temperature: float = 0.8,
):
    B, Kp1, _ = target_logits.shape
    K = Kp1 - 1
    probs = F.softmax(target_logits.float() / temperature, dim=-1)
    pt = probs[:, :K, :].gather(-1, draft_ids.long().unsqueeze(-1)).squeeze(-1)
    fb = target_logits.argmax(dim=-1).to(torch.int32)
    accept_mask = (uniform_rand <= (pt / draft_probs.clamp(min=1e-12))).to(torch.int32)
    cum = torch.cumprod(accept_mask, dim=-1)
    num_acc = cum.sum(dim=-1)
    out = torch.full((B, Kp1), -1, dtype=torch.int32, device=target_logits.device)
    out[:, :K] = torch.where(cum.bool(), draft_ids, out[:, :K])
    row_idx = torch.arange(B, device=target_logits.device)
    out[row_idx, num_acc] = fb[row_idx, num_acc]
    return out, num_acc


def bench(fn, device: torch.device, warmup: int = 15, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / iters


def main() -> None:
    device = pick_best_device()
    torch.musa.set_device(device)
    load_spec_verify_lib(force_rebuild=True)

    V = 151936  # Qwen3 exact vocab size (multiple of 8: 151936 = 18992 * 8)
    free_gib = torch.musa.mem_get_info(device)[0] / 1024**3
    configs = [
        (1, 2),
        (1, 4),
        (1, 8),
        (4, 2),
        (4, 4),
    ]
    if free_gib > 1.0:
        configs.extend([(8, 2), (16, 2), (16, 4)])

    print(
        f"{'B':>3} {'K':>2} | {'Greedy Eager->Fused us':<24} {'Sp':>6} {'Exact':>6} | "
        f"{'Reject Eager->Fused us':<24} {'Sp':>6} {'Exact':>6}"
    )
    print("-" * 92)

    rows = []
    for B, K in configs:
        torch.manual_seed(99)
        logits = torch.randn((B, K + 1, V), device=device, dtype=torch.bfloat16)
        preds_ref = logits.argmax(dim=-1).to(torch.int32)
        # Craft realistic ~70% acceptance draft_ids (first half match target argmax, rest perturbed)
        draft_ids = preds_ref[:, :K].clone()
        flip_mask = torch.rand((B, K), device=device) > 0.72
        draft_ids[flip_mask] = (draft_ids[flip_mask] + 17) % V
        draft_probs = torch.rand((B, K), device=device, dtype=torch.float32) * 0.5 + 0.05
        u_rand = torch.rand((B, K), device=device, dtype=torch.float32)

        ws_g = (
            torch.empty((B, K + 1), dtype=torch.int32, device=device),
            torch.empty((B,), dtype=torch.int32, device=device),
            torch.empty((B, K + 1), dtype=torch.int32, device=device),
        )
        ws_r = (
            torch.empty((B, K + 1), dtype=torch.int32, device=device),
            torch.empty((B,), dtype=torch.int32, device=device),
            torch.empty((B, K), dtype=torch.float32, device=device),
            torch.empty((B, K + 1), dtype=torch.int32, device=device),
        )

        # Bit-exact verification
        ref_go, ref_gn = eager_greedy_verify(logits, draft_ids)
        fus_go, fus_gn = spec_greedy_verify(logits, draft_ids, ws_g)
        torch.musa.synchronize(device)
        exact_g = bool(torch.equal(ref_go, fus_go) and torch.equal(ref_gn, fus_gn))

        ref_ro, ref_rn = eager_rejection_verify(logits, draft_ids, draft_probs, u_rand, 0.8)
        fus_ro, fus_rn = spec_rejection_verify(logits, draft_ids, draft_probs, u_rand, 0.8, ws_r)
        torch.musa.synchronize(device)
        exact_r = bool(torch.equal(ref_ro, fus_ro) and torch.equal(ref_rn, fus_rn))

        tg_e = bench(lambda: eager_greedy_verify(logits, draft_ids), device)
        tg_f = bench(lambda: spec_greedy_verify(logits, draft_ids, ws_g), device)
        tr_e = bench(lambda: eager_rejection_verify(logits, draft_ids, draft_probs, u_rand, 0.8), device)
        tr_f = bench(lambda: spec_rejection_verify(logits, draft_ids, draft_probs, u_rand, 0.8, ws_r), device)

        sp_g = tg_e / tg_f
        sp_r = tr_e / tr_f

        print(
            f"{B:>3} {K:>2} | {tg_e:>9.1f} -> {tg_f:>8.1f} us {sp_g:>5.2f}x {str(exact_g):>6} | "
            f"{tr_e:>9.1f} -> {tr_f:>8.1f} us {sp_r:>5.2f}x {str(exact_r):>6}"
        )
        rows.append(
            {
                "B": B,
                "K": K,
                "V": V,
                "greedy_eager_us": round(tg_e, 1),
                "greedy_fused_us": round(tg_f, 1),
                "greedy_speedup": round(sp_g, 2),
                "greedy_exact_match": exact_g,
                "rejection_eager_us": round(tr_e, 1),
                "rejection_fused_us": round(tr_f, 1),
                "rejection_speedup": round(sp_r, 2),
                "rejection_exact_match": exact_r,
            }
        )
        del logits, preds_ref, draft_ids, draft_probs, u_rand, ws_g, ws_r
        torch.musa.empty_cache()

    # Also prove 100% MUSA Graph capture compatibility for zero-host-sync decode step!
    B_g, K_g = 1, 4
    logits_g = torch.randn((B_g, K_g + 1, V), device=device, dtype=torch.bfloat16)
    draft_g = torch.randint(0, V, (B_g, K_g), device=device, dtype=torch.int32)
    ws_cap = (
        torch.empty((B_g, K_g + 1), dtype=torch.int32, device=device),
        torch.empty((B_g,), dtype=torch.int32, device=device),
        torch.empty((B_g, K_g + 1), dtype=torch.int32, device=device),
    )
    cap_stream = torch.musa.Stream(device=device)
    with torch.musa.stream(cap_stream):
        spec_greedy_verify(logits_g, draft_g, ws_cap)
    cap_stream.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, stream=cap_stream):
        spec_greedy_verify(logits_g, draft_g, ws_cap)
    torch.musa.synchronize(device)
    graph_us = bench(lambda: g.replay(), device)
    print(f"\n[Phase 7C] MUSA Graph Capture Verified (B=1, K=4, V=151936): graph_replay={graph_us:.1f} us (ZERO host sync!)")

    out_path = Path("results/phase7c_spec_verify_kernel.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7c_spec_verify_kernel",
        "device": torch.musa.get_device_name(device),
        "vocab_size": V,
        "max_greedy_speedup": max(r["greedy_speedup"] for r in rows),
        "max_rejection_speedup": max(r["rejection_speedup"] for r in rows),
        "all_exact_match": all(r["greedy_exact_match"] and r["rejection_exact_match"] for r in rows),
        "musa_graph_capture_b1_k4_us": round(graph_us, 1),
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
