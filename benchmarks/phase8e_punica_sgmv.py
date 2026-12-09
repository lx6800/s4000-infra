#!/usr/bin/env python3
"""Phase 8E: Native mp_22 Multi-LoRA Punica SGMV Serving Benchmark (16-64 Concurrent Adapters)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.punica_sgmv import load_punica_lib, punica_sgmv_bf16


def eager_multi_lora(y_base, x, a_all, b_all_rn, scales, adapter_ids, num_adapters):
    y = y_base.clone()
    for aid in range(num_adapters):
        mask = adapter_ids == aid
        if mask.any():
            xi = x[mask]
            # xi: [m, K], a_all[aid]: [R, K], b_all_rn[aid]: [R, N]
            delta = (xi @ a_all[aid].t()) @ b_all_rn[aid]
            y[mask] = y[mask] + (delta * scales[aid]).to(y.dtype)
    return y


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
    device = torch.device("musa:0")
    torch.musa.set_device(device)
    load_punica_lib(force_rebuild=True)

    configs = [
        ("BS16_16LoRA_R16_4096", 16, 16, 16, 4096, 4096),
        ("BS32_32LoRA_R16_4096", 32, 32, 16, 4096, 4096),
        ("BS64_32LoRA_R32_5120", 64, 32, 32, 5120, 5120),
        ("BS64_64LoRA_R16_4096", 64, 64, 16, 4096, 12288),
        ("BS128_32LoRA_R64_4096", 128, 32, 64, 4096, 4096),
    ]

    print(f"{'Config':<24} | {'Eager Loop us':>13} | {'Punica S4000 us':>15} | {'Speedup':>8} | {'Cosine':>9} | {'MaxErr':>8}")
    print("-" * 92)

    rows = []
    for name, T, num_a, R, K, N in configs:
        torch.manual_seed(2026)
        x = torch.randn((T, K), device=device, dtype=torch.bfloat16) * 0.2
        y_base = torch.randn((T, N), device=device, dtype=torch.bfloat16) * 0.2
        a_all = torch.randn((num_a, R, K), device=device, dtype=torch.bfloat16) * (K ** -0.5)
        b_all_rn = torch.randn((num_a, R, N), device=device, dtype=torch.bfloat16) * (R ** -0.5)
        scales = torch.full((num_a,), 2.0, device=device, dtype=torch.float32)
        adapter_ids = (torch.arange(T, device=device, dtype=torch.int32) % num_a).contiguous()
        tmp = torch.empty((T, R), device=device, dtype=torch.float32)

        ref = eager_multi_lora(y_base, x, a_all, b_all_rn, scales, adapter_ids, num_a)
        y_fus = y_base.clone()
        punica_sgmv_bf16(y_fus, x, a_all, b_all_rn, scales, adapter_ids, tmp)
        torch.musa.synchronize(device)

        cos = F.cosine_similarity(y_fus.float().flatten(), ref.float().flatten(), dim=0).item()
        max_err = (y_fus.float() - ref.float()).abs().max().item()

        t_eager = bench(lambda: eager_multi_lora(y_base, x, a_all, b_all_rn, scales, adapter_ids, num_a), device, warmup=5, iters=20)
        t_punica = bench(lambda: punica_sgmv_bf16(y_fus, x, a_all, b_all_rn, scales, adapter_ids, tmp), device, warmup=15, iters=80)
        sp = t_eager / t_punica

        print(f"{name:<24} | {t_eager:>13.1f} | {t_punica:>15.1f} | {sp:>7.2f}x | {cos:>9.6f} | {max_err:>8.5f}")
        rows.append(
            {
                "config": name,
                "T": T,
                "num_adapters": num_a,
                "rank": R,
                "K": K,
                "N": N,
                "eager_us": round(t_eager, 1),
                "punica_s4000_us": round(t_punica, 1),
                "speedup": round(sp, 2),
                "cosine_sim": round(cos, 6),
                "max_abs_err": round(max_err, 5),
            }
        )
        del x, y_base, a_all, b_all_rn, scales, adapter_ids, tmp, ref, y_fus
        torch.musa.empty_cache()

    out_path = Path("results/phase8e_punica_sgmv.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8e_punica_sgmv",
        "device": torch.musa.get_device_name(device),
        "max_speedup": max(r["speedup"] for r in rows),
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
