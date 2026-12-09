#!/usr/bin/env python3
"""Phase 8D: Native mp_22 Tile-Based 3D Gaussian Splatting (3DGS) 1080p Rasterizer Benchmark."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

from s4000_opt.gaussian_splat import load_3dgs_lib, rasterize_3dgs
from s4000_opt.raytracer import save_rgb_png


def make_3dgs_scene(num_gaussians: int, device: torch.device):
    """Build a rich 3D Gaussian scene: iridescent Trefoil Torus Knot + Saturn Ring + Nebula Halo."""
    torch.manual_seed(2026)
    n_knot = int(num_gaussians * 0.45)
    n_ring = int(num_gaussians * 0.35)
    n_core = num_gaussians - n_knot - n_ring

    # 1. Iridescent 3D Trefoil Knot
    t = torch.rand(n_knot, device=device) * (2.0 * math.pi)
    kx = torch.sin(t) + 2.0 * torch.sin(2.0 * t)
    ky = torch.cos(t) - 2.0 * torch.cos(2.0 * t)
    kz = -torch.sin(3.0 * t)
    knot_pts = torch.stack([kx, ky, kz], dim=-1) * 0.52 + torch.randn(n_knot, 3, device=device) * 0.14
    # Rainbow-iridescent palette along knot phase
    kr = 0.55 + 0.45 * torch.sin(t)
    kg = 0.50 + 0.45 * torch.sin(t + 2.1)
    kb = 0.60 + 0.40 * torch.sin(t + 4.2)
    knot_col = torch.stack([kr, kg, kb], dim=-1).clamp(0.05, 1.0)
    knot_sc = torch.rand(n_knot, 3, device=device) * 0.022 + 0.010
    knot_op = torch.rand(n_knot, device=device) * 0.45 + 0.45

    # 2. Tilted Luminous Planetary Ring (golden-cyan)
    ang = torch.rand(n_ring, device=device) * (2.0 * math.pi)
    rad = 1.65 + torch.randn(n_ring, device=device) * 0.28
    rx = rad * torch.cos(ang)
    ry = torch.randn(n_ring, device=device) * 0.04
    rz = rad * torch.sin(ang)
    # Tilt ring by 28 deg around X and 15 deg around Z
    c1, s1 = math.cos(0.49), math.sin(0.49)
    ry2 = ry * c1 - rz * s1
    rz2 = ry * s1 + rz * c1
    ring_pts = torch.stack([rx, ry2, rz2], dim=-1)
    u_mix = ((rad - 1.2) / 1.0).clamp(0.0, 1.0)
    ring_col = torch.stack([0.95 - 0.65 * u_mix, 0.72 + 0.20 * u_mix, 0.30 + 0.68 * u_mix], dim=-1)
    ring_sc = torch.rand(n_ring, 3, device=device) * 0.018 + 0.008
    ring_op = torch.rand(n_ring, device=device) * 0.40 + 0.30

    # 3. Glowing Starlight Core + Volumetric Halo
    phi = torch.rand(n_core, device=device) * (2.0 * math.pi)
    costh = torch.rand(n_core, device=device) * 2.0 - 1.0
    sinth = torch.sqrt((1.0 - costh * costh).clamp(min=0.0))
    rr = torch.pow(torch.rand(n_core, device=device), 0.7) * 0.65
    core_pts = torch.stack([rr * sinth * torch.cos(phi), rr * sinth * torch.sin(phi), rr * costh], dim=-1)
    core_col = torch.stack(
        [
            torch.full((n_core,), 1.0, device=device),
            0.85 - 0.35 * (rr / 0.65),
            0.55 + 0.45 * (rr / 0.65),
        ],
        dim=-1,
    )
    core_sc = torch.rand(n_core, 3, device=device) * 0.025 + 0.010
    core_op = torch.rand(n_core, device=device) * 0.50 + 0.35

    means3d = torch.cat([knot_pts, ring_pts, core_pts], dim=0).contiguous()
    colors = torch.cat([knot_col, ring_col, core_col], dim=0).contiguous()
    scales3d = torch.cat([knot_sc, ring_sc, core_sc], dim=0).contiguous()
    opacities = torch.cat([knot_op, ring_op, core_op], dim=0).contiguous()
    quats = torch.randn(num_gaussians, 4, device=device)
    quats = (quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)).contiguous()

    # Camera at (0, 0.4, -4.4) looking toward +Z (origin) -> world-to-camera translation (0, -0.3, +4.6)
    view_mat = torch.tensor(
        [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 4.5,
            0.0, 0.0, 0.0, 1.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    return means3d, scales3d, quats, colors, opacities, view_mat


def main() -> None:
    device = torch.device("musa:2")
    torch.musa.set_device(device)
    load_3dgs_lib(force_rebuild=True)

    width, height = 1920, 1080
    counts = [50000, 120000, 250000]

    print(f"{'Gaussians':>10} | {'Res':<11} | {'Tile Pairs':>12} | {'Frame ms':>9} | {'FPS':>7} | {'MG/s':>7}")
    print("-" * 70)

    rows = []
    hero_img = None
    for N in counts:
        means3d, scales3d, quats, colors, opacities, view_mat = make_3dgs_scene(N, device)
        # Warmup
        for _ in range(5):
            rgb, pairs = rasterize_3dgs(means3d, scales3d, quats, colors, opacities, view_mat, width, height)
        torch.musa.synchronize(device)

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            rgb, pairs = rasterize_3dgs(means3d, scales3d, quats, colors, opacities, view_mat, width, height)
        torch.musa.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        fps = 1000.0 / ms
        mgs = (N / (ms * 1e-3)) / 1e6

        print(f"{N:>10,} | {f'{width}x{height}':<11} | {pairs:>12,} | {ms:>9.2f} | {fps:>7.1f} | {mgs:>7.1f}")
        rows.append(
            {
                "num_gaussians": N,
                "width": width,
                "height": height,
                "tile_pairs": pairs,
                "frame_ms": round(ms, 2),
                "fps": round(fps, 1),
                "mega_gaussians_per_sec": round(mgs, 2),
            }
        )
        if N == 120000:
            hero_img = rgb.cpu()
        del means3d, scales3d, quats, colors, opacities, rgb
        torch.musa.empty_cache()

    img_path = Path("docs/assets/s4000_3dgs_1080p.png")
    save_rgb_png(hero_img, img_path)
    print(f"\nSaved {img_path} (120,000 3D Gaussians @ 1920x1080)")

    out_path = Path("results/phase8d_3dgs.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8d_3dgs",
        "device": torch.musa.get_device_name(device),
        "rendered_image": str(img_path),
        "peak_1080p_fps": max(r["fps"] for r in rows),
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
