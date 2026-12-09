#!/usr/bin/env python3
"""Phase 7D: Native mp_22 INT8 Video-DiT Engine Benchmark (Wan2.2 / Flux 3D Video DiT)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.dit_int8 import (
    dit_rope_3d_qk,
    fused_adaln_modulate_int8,
    fused_gate_res_adaln_int8,
    load_dit_int8_lib,
)


def pick_best_device() -> torch.device:
    best_i, best_free = 0, -1
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        if free > best_free:
            best_i, best_free = i, free
    print(f"[Phase 7D] Selected musa:{best_i} (free={best_free / 1024**3:.2f} GiB)")
    return torch.device(f"musa:{best_i}")


def bench(fn, device: torch.device, warmup: int = 15, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / iters


def eager_adaln_int8(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6):
    y = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    y = y * (1.0 + scale.float()) + shift.float()
    sc = (y.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    yq = torch.round(y / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return yq, sc


def eager_gate_res_adaln_int8(
    residual: torch.Tensor,
    proj: torch.Tensor,
    gate: torch.Tensor,
    shift2: torch.Tensor,
    scale2: torch.Tensor,
    eps: float = 1e-6,
):
    res_new = (residual.float() + gate.float() * proj.float()).to(torch.bfloat16)
    yq, sc = eager_adaln_int8(res_new, shift2, scale2, eps)
    return res_new, yq, sc


def eager_dit_rope_3d_qk(q: torch.Tensor, k: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor):
    # Interleaved complex-pair RoPE
    c = cos_t.unsqueeze(1)  # [T, 1, D/2]
    s = sin_t.unsqueeze(1)
    q0, q1 = q[..., 0::2].float(), q[..., 1::2].float()
    k0, k1 = k[..., 0::2].float(), k[..., 1::2].float()
    qo = torch.stack([q0 * c - q1 * s, q0 * s + q1 * c], dim=-1).flatten(-2).to(torch.bfloat16)
    ko = torch.stack([k0 * c - k1 * s, k0 * s + k1 * c], dim=-1).flatten(-2).to(torch.bfloat16)
    return qo, ko


def main() -> None:
    device = pick_best_device()
    torch.musa.set_device(device)
    load_dit_int8_lib(force_rebuild=True)

    # Wan2.2-1.3B / 14B & Flux-Dev Video DiT token geometries
    configs = [
        ("Wan2.2_480p_4096x3072", 4096, 3072, 24, 128),
        ("Wan2.2_720p_16384x3072", 16384, 3072, 24, 128),
        ("Wan2.2_14B_8192x5120", 8192, 5120, 40, 128),
    ]

    results = []
    print(
        f"{'Config':<25} | {'AdaLN+Q8 (Eager->Fused)':<26} | {'GateRes+AdaLN+Q8':<24} | {'3D DiT RoPE QK':<22}"
    )
    print("-" * 105)

    for name, T, H, num_heads, head_dim in configs:
        torch.manual_seed(7)
        x = torch.randn((T, H), device=device, dtype=torch.bfloat16)
        proj = torch.randn((T, H), device=device, dtype=torch.bfloat16)
        shift = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.1
        scale = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.1
        gate = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.5

        out_i8 = torch.empty((T, H), device=device, dtype=torch.int8)
        out_sc = torch.empty((T,), device=device, dtype=torch.float32)

        # 1. AdaLN-Zero + INT8 Quant accuracy & timing
        ref_i8, ref_sc = eager_adaln_int8(x, shift, scale)
        fused_adaln_modulate_int8(x, shift, scale, out_i8=out_i8, out_scales=out_sc)
        torch.musa.synchronize(device)
        deq_ref = ref_i8.float() * ref_sc.unsqueeze(-1)
        deq_fus = out_i8.float() * out_sc.unsqueeze(-1)
        cos_adaln = F.cosine_similarity(deq_ref.flatten(), deq_fus.flatten(), dim=0).item()
        sc_rel_adaln = ((out_sc - ref_sc).abs() / ref_sc.clamp(min=1e-8)).max().item()

        t_adaln_eager = bench(lambda: eager_adaln_int8(x, shift, scale), device)
        t_adaln_fused = bench(lambda: fused_adaln_modulate_int8(x, shift, scale, out_i8=out_i8, out_scales=out_sc), device)
        sp_adaln = t_adaln_eager / t_adaln_fused

        # 2. Gate-Residual + Next AdaLN-Zero + INT8 Quant accuracy & timing
        res_copy_ref = x.clone()
        res_copy_fus = x.clone()
        ref_res, ref_i8_2, ref_sc_2 = eager_gate_res_adaln_int8(res_copy_ref, proj, gate, shift, scale)
        fused_gate_res_adaln_int8(res_copy_fus, proj, gate, shift, scale, out_i8=out_i8, out_scales=out_sc)
        torch.musa.synchronize(device)
        cos_gres = F.cosine_similarity(
            (ref_i8_2.float() * ref_sc_2.unsqueeze(-1)).flatten(),
            (out_i8.float() * out_sc.unsqueeze(-1)).flatten(),
            dim=0,
        ).item()
        res_max_diff = (ref_res.float() - res_copy_fus.float()).abs().max().item()

        t_gres_eager = bench(lambda: eager_gate_res_adaln_int8(x, proj, gate, shift, scale), device)
        t_gres_fused = bench(
            lambda: fused_gate_res_adaln_int8(res_copy_fus, proj, gate, shift, scale, out_i8=out_i8, out_scales=out_sc),
            device,
        )
        sp_gres = t_gres_eager / t_gres_fused

        # 3. 3D Video-DiT QK RoPE accuracy & timing
        q = torch.randn((T, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        k = torch.randn((T, num_heads, head_dim), device=device, dtype=torch.bfloat16)
        angles = torch.randn((T, head_dim // 2), device=device, dtype=torch.float32)
        cos_t, sin_t = torch.cos(angles).contiguous(), torch.sin(angles).contiguous()
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)

        ref_qo, ref_ko = eager_dit_rope_3d_qk(q, k, cos_t, sin_t)
        dit_rope_3d_qk(q, k, cos_t, sin_t, q_out, k_out)
        torch.musa.synchronize(device)
        rope_max_err = max(
            (q_out.float() - ref_qo.float()).abs().max().item(),
            (k_out.float() - ref_ko.float()).abs().max().item(),
        )

        t_rope_eager = bench(lambda: eager_dit_rope_3d_qk(q, k, cos_t, sin_t), device)
        t_rope_fused = bench(lambda: dit_rope_3d_qk(q, k, cos_t, sin_t, q_out, k_out), device)
        sp_rope = t_rope_eager / t_rope_fused

        # Total non-GEMM DiT block overhead saved across 30-layer Wan2.2 step
        eager_block_us = t_adaln_eager + t_gres_eager + t_rope_eager
        fused_block_us = t_adaln_fused + t_gres_fused + t_rope_fused
        sp_block = eager_block_us / fused_block_us

        print(
            f"{name:<25} | {t_adaln_eager:>6.0f}->{t_adaln_fused:>5.0f} us ({sp_adaln:>5.2f}x) | "
            f"{t_gres_eager:>6.0f}->{t_gres_fused:>5.0f} us ({sp_gres:>4.2f}x) | "
            f"{t_rope_eager:>6.0f}->{t_rope_fused:>5.0f} us ({sp_rope:>4.2f}x)"
        )
        results.append(
            {
                "config": name,
                "T": T,
                "H": H,
                "num_heads": num_heads,
                "head_dim": head_dim,
                "adaln_int8": {
                    "eager_us": round(t_adaln_eager, 1),
                    "fused_us": round(t_adaln_fused, 1),
                    "speedup": round(sp_adaln, 2),
                    "cosine_sim": round(cos_adaln, 6),
                    "scale_rel_err": round(sc_rel_adaln, 7),
                },
                "gate_res_adaln_int8": {
                    "eager_us": round(t_gres_eager, 1),
                    "fused_us": round(t_gres_fused, 1),
                    "speedup": round(sp_gres, 2),
                    "cosine_sim": round(cos_gres, 6),
                    "residual_max_diff": round(res_max_diff, 5),
                },
                "dit_rope_3d_qk": {
                    "eager_us": round(t_rope_eager, 1),
                    "fused_us": round(t_rope_fused, 1),
                    "speedup": round(sp_rope, 2),
                    "max_abs_err": round(rope_max_err, 5),
                },
                "combined_non_gemm_block_speedup": round(sp_block, 2),
                "saved_ms_per_30layer_step": round((eager_block_us - fused_block_us) * 30 / 1000.0, 2),
            }
        )
        del x, proj, shift, scale, gate, out_i8, out_sc, res_copy_ref, res_copy_fus, q, k, q_out, k_out
        torch.musa.empty_cache()

    out_path = Path("results/phase7d_dit_int8.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7d_dit_int8",
        "device": torch.musa.get_device_name(device),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
