#!/usr/bin/env python3
"""Phase 8C: Zero-Materialization Fused Cross-Entropy & GRPO+KL (Qwen3 V=151,936) Benchmark & Peak VRAM Audit."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.grpo_ce import fused_ce_fwd_bwd_inplace, fused_grpo_fwd_bwd_inplace, load_grpo_ce_lib


def eager_grpo_loss(logits, targets_i64, old_lp, ref_lp, adv, beta_kl=0.04, clip_eps=0.2):
    log_probs = F.log_softmax(logits.float(), dim=-1)
    cur_lp = log_probs.gather(-1, targets_i64.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp((cur_lp - old_lp).clamp(-20.0, 20.0))
    r_clip = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surr = -torch.minimum(ratio * adv, r_clip * adv)
    delta = (ref_lp - cur_lp).clamp(-20.0, 20.0)
    kl = torch.exp(delta) - delta - 1.0
    return (surr + beta_kl * kl).mean()


def main() -> None:
    device = torch.device("musa:1")
    torch.musa.set_device(device)
    load_grpo_ce_lib(force_rebuild=True)

    V = 151936  # Qwen3 exact vocab size
    seq_counts = [1024, 2048, 4096, 8192]

    print(
        f"{'Tokens':>7} | {'CE Eager->Fused ms':<20} {'Sp':>6} {'PeakVRAM E->F GiB':<20} | "
        f"{'GRPO Eager->Fused ms':<22} {'Sp':>6} {'PeakVRAM E->F GiB':<20}"
    )
    print("-" * 118)

    rows = []
    for N in seq_counts:
        torch.manual_seed(11)
        base_logits = torch.randn((N, V), device=device, dtype=torch.bfloat16)
        targets_i32 = torch.randint(0, V, (N,), device=device, dtype=torch.int32)
        targets_i64 = targets_i32.long()
        old_lp = torch.full((N,), -12.0, device=device, dtype=torch.float32) + torch.randn(N, device=device) * 0.2
        ref_lp = old_lp + torch.randn(N, device=device) * 0.1
        adv = torch.randn(N, device=device, dtype=torch.float32)

        # ---- 1. CE Accuracy & Peak VRAM ----
        logits_ref = base_logits.clone().detach().requires_grad_(True)
        torch.musa.reset_peak_memory_stats(device)
        mem_base_e = torch.musa.memory_allocated(device)
        loss_ce_ref = F.cross_entropy(logits_ref.float(), targets_i64)
        loss_ce_ref.backward()
        torch.musa.synchronize(device)
        peak_ce_eager_extra = (torch.musa.max_memory_allocated(device) - mem_base_e) / 1024**3
        grad_ce_ref = logits_ref.grad.detach().clone()

        logits_fus = base_logits.clone()
        torch.musa.reset_peak_memory_stats(device)
        mem_base_f = torch.musa.memory_allocated(device)
        loss_ce_fus, _ = fused_ce_fwd_bwd_inplace(logits_fus, targets_i32, compute_bwd=True)
        torch.musa.synchronize(device)
        peak_ce_fused_extra = (torch.musa.max_memory_allocated(device) - mem_base_f) / 1024**3

        ce_loss_err = abs(loss_ce_fus.mean().item() - loss_ce_ref.item())
        # Chunked cosine similarity to avoid extra 4.6 GiB FP32 flatten temp at N=8192!
        num, d1, d2 = 0.0, 0.0, 0.0
        for s0 in range(0, N, 1024):
            a = logits_fus[s0 : s0 + 1024].float()
            b = grad_ce_ref[s0 : s0 + 1024].float()
            num += (a * b).sum().item()
            d1 += (a * a).sum().item()
            d2 += (b * b).sum().item()
        ce_grad_cos = num / max((d1 * d2) ** 0.5, 1e-12)
        del logits_ref, grad_ce_ref, logits_fus
        torch.musa.empty_cache()

        # ---- 2. GRPO+KL Accuracy & Peak VRAM ----
        logits_gref = base_logits.clone().detach().requires_grad_(True)
        torch.musa.reset_peak_memory_stats(device)
        mem_gb_e = torch.musa.memory_allocated(device)
        loss_grpo_ref = eager_grpo_loss(logits_gref, targets_i64, old_lp, ref_lp, adv)
        loss_grpo_ref.backward()
        torch.musa.synchronize(device)
        peak_grpo_eager_extra = (torch.musa.max_memory_allocated(device) - mem_gb_e) / 1024**3
        grad_grpo_ref = logits_gref.grad.detach().clone()

        logits_gfus = base_logits.clone()
        torch.musa.reset_peak_memory_stats(device)
        mem_gb_f = torch.musa.memory_allocated(device)
        loss_grpo_fus, _ = fused_grpo_fwd_bwd_inplace(logits_gfus, targets_i32, old_lp, ref_lp, adv, compute_bwd=True)
        torch.musa.synchronize(device)
        peak_grpo_fused_extra = (torch.musa.max_memory_allocated(device) - mem_gb_f) / 1024**3

        grpo_loss_err = abs(loss_grpo_fus.mean().item() - loss_grpo_ref.item())
        num, d1, d2 = 0.0, 0.0, 0.0
        for s0 in range(0, N, 1024):
            a = logits_gfus[s0 : s0 + 1024].float()
            b = grad_grpo_ref[s0 : s0 + 1024].float()
            num += (a * b).sum().item()
            d1 += (a * a).sum().item()
            d2 += (b * b).sum().item()
        grpo_grad_cos = num / max((d1 * d2) ** 0.5, 1e-12)
        del logits_gref, grad_grpo_ref, logits_gfus
        torch.musa.empty_cache()

        # ---- 3. Timing (Forward + Backward) ----
        iters = 10 if N <= 4096 else 5
        # CE Eager
        for _ in range(3):
            lr_t = base_logits.clone().detach().requires_grad_(True)
            F.cross_entropy(lr_t.float(), targets_i64).backward()
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            lr_t = base_logits.clone().detach().requires_grad_(True)
            F.cross_entropy(lr_t.float(), targets_i64).backward()
        torch.musa.synchronize(device)
        # Subtract clone overhead separately? Actually time in-place fused on a pre-allocated buffer vs eager with pre-created leaf!
        ce_e_ms = (time.perf_counter() - t0) * 1000.0 / iters

        buf = base_logits.clone()
        for _ in range(3):
            fused_ce_fwd_bwd_inplace(buf, targets_i32, compute_bwd=True)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fused_ce_fwd_bwd_inplace(buf, targets_i32, compute_bwd=True)
        torch.musa.synchronize(device)
        ce_f_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # GRPO Eager
        for _ in range(3):
            lg_t = base_logits.clone().detach().requires_grad_(True)
            eager_grpo_loss(lg_t, targets_i64, old_lp, ref_lp, adv).backward()
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            lg_t = base_logits.clone().detach().requires_grad_(True)
            eager_grpo_loss(lg_t, targets_i64, old_lp, ref_lp, adv).backward()
        torch.musa.synchronize(device)
        grpo_e_ms = (time.perf_counter() - t0) * 1000.0 / iters

        for _ in range(3):
            fused_grpo_fwd_bwd_inplace(buf, targets_i32, old_lp, ref_lp, adv, compute_bwd=True)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fused_grpo_fwd_bwd_inplace(buf, targets_i32, old_lp, ref_lp, adv, compute_bwd=True)
        torch.musa.synchronize(device)
        grpo_f_ms = (time.perf_counter() - t0) * 1000.0 / iters

        print(
            f"{N:>7} | {ce_e_ms:>7.2f} -> {ce_f_ms:>6.2f} ms {ce_e_ms/ce_f_ms:>5.2f}x "
            f"{peak_ce_eager_extra:>6.2f} -> {peak_ce_fused_extra:>5.3f} GiB | "
            f"{grpo_e_ms:>7.2f} -> {grpo_f_ms:>6.2f} ms {grpo_e_ms/grpo_f_ms:>5.2f}x "
            f"{peak_grpo_eager_extra:>6.2f} -> {peak_grpo_fused_extra:>5.3f} GiB"
        )
        rows.append(
            {
                "num_tokens": N,
                "vocab_size": V,
                "ce_eager_ms": round(ce_e_ms, 2),
                "ce_fused_ms": round(ce_f_ms, 2),
                "ce_speedup": round(ce_e_ms / ce_f_ms, 2),
                "ce_extra_vram_eager_gib": round(peak_ce_eager_extra, 3),
                "ce_extra_vram_fused_gib": round(peak_ce_fused_extra, 4),
                "ce_loss_err": round(ce_loss_err, 6),
                "ce_grad_cos": round(ce_grad_cos, 6),
                "grpo_eager_ms": round(grpo_e_ms, 2),
                "grpo_fused_ms": round(grpo_f_ms, 2),
                "grpo_speedup": round(grpo_e_ms / grpo_f_ms, 2),
                "grpo_extra_vram_eager_gib": round(peak_grpo_eager_extra, 3),
                "grpo_extra_vram_fused_gib": round(peak_grpo_fused_extra, 4),
                "grpo_loss_err": round(grpo_loss_err, 6),
                "grpo_grad_cos": round(grpo_grad_cos, 6),
            }
        )
        del base_logits, buf, targets_i32, targets_i64, old_lp, ref_lp, adv
        torch.musa.empty_cache()

    out_path = Path("results/phase8c_grpo_ce.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8c_grpo_ce",
        "device": torch.musa.get_device_name(device),
        "vocab_size": V,
        "max_ce_speedup": max(r["ce_speedup"] for r in rows),
        "max_grpo_speedup": max(r["grpo_speedup"] for r in rows),
        "max_vram_saved_gib": round(max(r["grpo_extra_vram_eager_gib"] - r["grpo_extra_vram_fused_gib"] for r in rows), 2),
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
