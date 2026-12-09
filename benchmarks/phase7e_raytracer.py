#!/usr/bin/env python3
"""Phase 7E: Native mp_22 Monte Carlo Path Tracing Raytracer (Interleaved Multi-GPU Scaling)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401

from s4000_opt.raytracer import launch_pathtrace_strided, load_raytracer_lib, render_tile, save_rgb_png


def get_usable_gpus(min_free_gib: float = 0.20) -> list[int]:
    gpus = []
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        if free / 1024**3 >= min_free_gib:
            gpus.append((free, i))
    gpus.sort(reverse=True)
    return [i for _, i in gpus]


def bench_multi_gpu_interleaved(gpu_ids: list[int], width: int, height: int, spp: int, max_bounces: int = 8):
    n = len(gpu_ids)
    # Warmup all GPUs cleanly
    for gid in gpu_ids:
        render_tile(width, height, 0, max(1, height // 16), spp=4, max_bounces=max_bounces, device=torch.device(f"musa:{gid}"))

    # Pre-allocate per-GPU buffers outside the timed window so multi-GPU launch is 100% async!
    lib = load_raytracer_lib()
    bufs = []
    for idx, gid in enumerate(gpu_ids):
        dev = torch.device(f"musa:{gid}")
        torch.musa.set_device(dev)
        num_rows = (height - 1 - idx) // n + 1
        rgb = torch.empty((num_rows, width, 3), dtype=torch.uint8, device=dev)
        ctr = torch.zeros((1,), dtype=torch.int64, device=dev)
        stream = torch.musa.current_stream(dev).musa_stream
        bufs.append((idx, gid, dev, rgb, ctr, stream))
    for _, _, dev, _, _, _ in bufs:
        torch.musa.synchronize(dev)

    t0 = time.perf_counter()
    # Launch ALL GPUs asynchronously back-to-back with interleaved scanlines (perfect ray-bounce load balance!)
    for idx, gid, dev, rgb, ctr, stream in bufs:
        torch.musa.set_device(dev)
        rc = lib.s4000_pathtrace_tile(
            rgb.data_ptr(), ctr.data_ptr(), width, height, idx, n, spp, max_bounces, stream
        )
        if rc != 0:
            raise RuntimeError(f"s4000_pathtrace_tile failed on gpu={gid}: {rc}")
    # Now wait for all GPUs to finish
    for _, _, dev, _, _, _ in bufs:
        torch.musa.synchronize(dev)
    dt = time.perf_counter() - t0

    total_rays = sum(int(ctr.item()) for _, _, _, _, ctr, _ in bufs)
    mrays_s = total_rays / dt / 1e6
    tiles = [(idx, rgb) for idx, _, _, rgb, _, _ in bufs]
    return tiles, dt, total_rays, mrays_s


def assemble_interleaved(tiles: list[tuple[int, torch.Tensor]], width: int, height: int) -> torch.Tensor:
    n = len(tiles)
    full = torch.empty((height, width, 3), dtype=torch.uint8)
    for idx, rgb in tiles:
        full[idx::n] = rgb.cpu()
    return full


def main() -> None:
    load_raytracer_lib(force_rebuild=True)
    gpus = get_usable_gpus(0.20)
    print(f"[Phase 7E] Usable MTT S4000 GPUs (ordered by free VRAM): {gpus}")

    width, height = 1920, 1080
    max_bounces = 8
    results = []

    print(f"{'GPUs':<10} | {'Res':<11} | {'SPP':>4} | {'Time ms':>9} | {'Total Rays':>14} | {'MRays/s':>9} | {'FPS':>6} | {'Scaling':>8}")
    print("-" * 92)

    primary_gpu = gpus[0]
    single_64_mrays = None
    for spp in [16, 64, 256]:
        tiles, dt, rays, mrays_s = bench_multi_gpu_interleaved([primary_gpu], width, height, spp, max_bounces)
        fps = 1.0 / dt
        print(
            f"{'1x S4000':<10} | {f'{width}x{height}':<11} | {spp:>4} | "
            f"{dt*1000:>9.2f} | {rays:>14,} | {mrays_s:>9.1f} | {fps:>6.2f} | {'1.00x':>8}"
        )
        results.append(
            {
                "num_gpus": 1,
                "gpu_ids": [primary_gpu],
                "width": width,
                "height": height,
                "spp": spp,
                "max_bounces": max_bounces,
                "time_ms": round(dt * 1000.0, 2),
                "total_rays": rays,
                "mrays_per_sec": round(mrays_s, 2),
                "fps": round(fps, 3),
                "scaling_vs_1gpu": 1.0,
            }
        )
        if spp == 64:
            single_64_mrays = mrays_s

    for ng in [2, 3]:
        if len(gpus) >= ng:
            sub = gpus[:ng]
            tiles, dt, rays, mrays_s = bench_multi_gpu_interleaved(sub, width, height, 64, max_bounces)
            fps = 1.0 / dt
            scaling = mrays_s / single_64_mrays if single_64_mrays else 1.0
            print(
                f"{f'{ng}x S4000':<10} | {f'{width}x{height}':<11} | {64:>4} | "
                f"{dt*1000:>9.2f} | {rays:>14,} | {mrays_s:>9.1f} | {fps:>6.2f} | {scaling:>7.2f}x"
            )
            results.append(
                {
                    "num_gpus": ng,
                    "gpu_ids": sub,
                    "width": width,
                    "height": height,
                    "spp": 64,
                    "max_bounces": max_bounces,
                    "time_ms": round(dt * 1000.0, 2),
                    "total_rays": rays,
                    "mrays_per_sec": round(mrays_s, 2),
                    "fps": round(fps, 3),
                    "scaling_vs_1gpu": round(scaling, 3),
                }
            )

    # Render final 1920x1080 256 SPP hero frame on all available GPUs
    render_gpus = gpus[: min(len(gpus), 3)]
    tiles_hq, dt_hq, rays_hq, mrays_hq = bench_multi_gpu_interleaved(render_gpus, width, height, 256, max_bounces)
    full_img = assemble_interleaved(tiles_hq, width, height)
    img_path = Path("docs/assets/s4000_raytrace_1080p.png")
    save_rgb_png(full_img, img_path)
    print(
        f"\nSaved {img_path} ({width}x{height} 256 SPP on {len(render_gpus)}x S4000 in "
        f"{dt_hq*1000:.1f} ms, {mrays_hq:.1f} MRays/s, {rays_hq:,} rays)"
    )

    out_path = Path("results/phase7e_raytracer.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7e_raytracer",
        "device": torch.musa.get_device_name(primary_gpu),
        "sharding": "interleaved_scanlines_async_multi_gpu",
        "hq_render": {
            "path": str(img_path),
            "num_gpus": len(render_gpus),
            "spp": 256,
            "time_ms": round(dt_hq * 1000.0, 2),
            "total_rays": rays_hq,
            "mrays_per_sec": round(mrays_hq, 2),
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
