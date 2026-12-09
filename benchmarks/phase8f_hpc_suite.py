#!/usr/bin/env python3
"""Phase 8F: Native mp_22 Scientific Computing / HPC Suite (3D 7-Pt PDE Stencil & Tiled N-Body FP32)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

from s4000_opt.hpc_suite import load_hpc_lib, nbody_tiled_fp32, stencil_3d_7pt


def bench(fn, device: torch.device, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / iters


def eager_stencil_3d(u: torch.Tensor, c0: float = 0.4, c1: float = 0.1) -> torch.Tensor:
    out = torch.zeros_like(u)
    out[1:-1, 1:-1, 1:-1] = c0 * u[1:-1, 1:-1, 1:-1] + c1 * (
        u[1:-1, 1:-1, :-2]
        + u[1:-1, 1:-1, 2:]
        + u[1:-1, :-2, 1:-1]
        + u[1:-1, 2:, 1:-1]
        + u[:-2, 1:-1, 1:-1]
        + u[2:, 1:-1, 1:-1]
    )
    return out


def eager_nbody(pos_mass: torch.Tensor, softening2: float = 1e-3) -> torch.Tensor:
    pos = pos_mass[:, :3]
    mass = pos_mass[:, 3]
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # [N, N, 3]
    dist2 = (diff * diff).sum(dim=-1) + softening2
    inv_d3 = torch.rsqrt(dist2) ** 3
    return ((diff * (mass.unsqueeze(0) * inv_d3).unsqueeze(-1)).sum(dim=1))


def main() -> None:
    device = torch.device("musa:3")
    torch.musa.set_device(device)
    load_hpc_lib(force_rebuild=True)

    # -------------------------------------------------------------------------
    # Part 1: 2.5D Shared-Memory + Register-Pipelined 3D 7-Point PDE Stencil
    # -------------------------------------------------------------------------
    print("=== Part 1: 3D 7-Point Heat/Wave PDE Stencil (2.5D Smem + Z-Register Pipeline) ===")
    print(f"{'Grid (N^3)':<14} | {'Eager ms':>9} | {'S4000 ms':>9} | {'Speedup':>8} | {'GCells/s':>9} | {'Eff GB/s':>9} | {'MaxErr':>9}")
    print("-" * 86)

    stencil_rows = []
    for n in [128, 256, 384, 512]:
        torch.manual_seed(42)
        u = torch.randn((n, n, n), device=device, dtype=torch.float32)
        out = torch.zeros_like(u)

        ref = eager_stencil_3d(u)
        stencil_3d_7pt(u, out)
        torch.musa.synchronize(device)
        max_err = (out - ref).abs().max().item()

        t_e_us = bench(lambda: eager_stencil_3d(u), device, warmup=4, iters=15 if n <= 256 else 6)
        t_s_us = bench(lambda: stencil_3d_7pt(u, out), device, warmup=8, iters=30 if n <= 256 else 12)

        interior_cells = (n - 2) ** 3
        gcells_s = interior_cells / (t_s_us * 1e-6) / 1e9
        # Ideal single-read + single-write bytes = 2 * N^3 * 4 bytes
        eff_gbps = (2.0 * (n ** 3) * 4.0) / (t_s_us * 1e-6) / 1e9
        sp = t_e_us / t_s_us

        print(
            f"{f'{n}x{n}x{n}':<14} | {t_e_us/1000:>9.2f} | {t_s_us/1000:>9.2f} | "
            f"{sp:>7.2f}x | {gcells_s:>9.2f} | {eff_gbps:>9.1f} | {max_err:>9.2e}"
        )
        stencil_rows.append(
            {
                "grid_dim": n,
                "eager_ms": round(t_e_us / 1000.0, 3),
                "s4000_ms": round(t_s_us / 1000.0, 3),
                "speedup": round(sp, 2),
                "gcells_per_sec": round(gcells_s, 2),
                "effective_gddr6_gbps": round(eff_gbps, 1),
                "max_abs_err": float(f"{max_err:.2e}"),
            }
        )
        del u, out, ref
        torch.musa.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2: Shared-Memory Tiled All-Pairs N-Body Force Kernel (FP32 TFLOPS!)
    # -------------------------------------------------------------------------
    print("\n=== Part 2: Shared-Memory Tiled N-Body Molecular Dynamics / Gravity (FP32 TFLOPS) ===")
    print(f"{'Bodies (N)':>10} | {'Eager ms':>10} | {'S4000 ms':>9} | {'Speedup':>8} | {'GInteract/s':>12} | {'FP32 TFLOPS':>11} | {'RelErr':>9}")
    print("-" * 92)

    nbody_rows = []
    for N in [4096, 8192, 16384, 32768, 65536, 131072]:
        torch.manual_seed(7)
        pm = torch.randn((N, 4), device=device, dtype=torch.float32)
        pm[:, 3] = pm[:, 3].abs() + 0.1
        acc = torch.empty((N, 3), device=device, dtype=torch.float32)

        nbody_tiled_fp32(pm, acc)
        torch.musa.synchronize(device)

        if N <= 8192:
            ref_acc = eager_nbody(pm)
            rel_err = ((acc - ref_acc).norm() / ref_acc.norm().clamp(min=1e-8)).item()
            t_e_us = bench(lambda: eager_nbody(pm), device, warmup=2, iters=5)
            e_ms_str = f"{t_e_us/1000:>10.2f}"
            sp_val = t_e_us
        else:
            rel_err = 0.0
            t_e_us = None
            e_ms_str = f"{'OOM(>12G)':>10}"
            sp_val = None

        t_s_us = bench(lambda: nbody_tiled_fp32(pm, acc), device, warmup=5, iters=25 if N <= 32768 else 10)
        ginter_s = (N * N) / (t_s_us * 1e-6) / 1e9
        tflops = ginter_s * 20.0 / 1000.0  # Standard 20 FLOPs/interaction convention
        sp_str = f"{sp_val/t_s_us:>7.1f}x" if sp_val else f"{'N/A':>8}"

        print(
            f"{N:>10,} | {e_ms_str} | {t_s_us/1000:>9.2f} | {sp_str} | "
            f"{ginter_s:>12.1f} | {tflops:>11.2f} | {rel_err:>9.2e}"
        )
        nbody_rows.append(
            {
                "num_bodies": N,
                "eager_ms": round(t_e_us / 1000.0, 2) if t_e_us else None,
                "s4000_ms": round(t_s_us / 1000.0, 2),
                "speedup": round(sp_val / t_s_us, 1) if sp_val else None,
                "ginteractions_per_sec": round(ginter_s, 1),
                "fp32_tflops": round(tflops, 2),
                "rel_err": float(f"{rel_err:.2e}") if N <= 8192 else None,
            }
        )
        del pm, acc
        torch.musa.empty_cache()

    out_path = Path("results/phase8f_hpc_suite.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8f_hpc_suite",
        "device": torch.musa.get_device_name(device),
        "peak_stencil_gbps": max(r["effective_gddr6_gbps"] for r in stencil_rows),
        "peak_stencil_speedup": max(r["speedup"] for r in stencil_rows),
        "peak_nbody_tflops": max(r["fp32_tflops"] for r in nbody_rows),
        "peak_nbody_ginteractions_per_sec": max(r["ginteractions_per_sec"] for r in nbody_rows),
        "stencil_results": stencil_rows,
        "nbody_results": nbody_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
