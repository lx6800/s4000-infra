#!/usr/bin/env python3
"""Phase 1 Microbenchmark: 8xS4000 P2P Matrix, PCIe H2D/D2H Contiguous vs Scattered DMA, and MCCL Sweep."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def bench_p2p_matrix(size_mb: int = 64, iters: int = 15) -> dict:
    """Measure 8x8 directed GPU-to-GPU copy_ bandwidth in GB/s."""
    n = torch.musa.device_count()
    n_bytes = size_mb * 1024 * 1024
    n_elems = n_bytes // 4
    bufs = [torch.empty(n_elems, dtype=torch.float32, device=f"musa:{i}") for i in range(n)]
    for b in bufs:
        b.fill_(1.0)
    torch.musa.synchronize()

    matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    intra_mpb = []
    cross_node = []

    for src_i in range(n):
        for dst_i in range(n):
            if src_i == dst_i:
                continue
            dst = bufs[dst_i]
            src = bufs[src_i]
            # Warmup
            for _ in range(3):
                dst.copy_(src)
            torch.musa.synchronize(src_i)
            torch.musa.synchronize(dst_i)

            t0 = time.perf_counter()
            for _ in range(iters):
                dst.copy_(src)
            torch.musa.synchronize(src_i)
            torch.musa.synchronize(dst_i)
            sec = (time.perf_counter() - t0) / iters
            bw = round(n_bytes / sec / 1e9, 2)
            matrix[src_i][dst_i] = bw
            if (src_i < 4 and dst_i < 4) or (src_i >= 4 and dst_i >= 4):
                intra_mpb.append(bw)
            else:
                cross_node.append(bw)

    del bufs
    torch.musa.empty_cache()
    return {
        "size_mb": size_mb,
        "matrix_gbs": matrix,
        "intra_group_0_3_and_4_7_avg_gbs": round(sum(intra_mpb) / max(len(intra_mpb), 1), 2),
        "cross_group_0_3_to_4_7_avg_gbs": round(sum(cross_node) / max(len(cross_node), 1), 2),
    }


def bench_pcie_dma(device: str = "musa:0") -> dict:
    """Measure contiguous Pinned/Unpinned H2D & D2H bandwidth plus scattered small-page cliff."""
    sizes_kb = [4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144]
    contiguous = []
    for kb in sizes_kb:
        n_bytes = kb * 1024
        n_elems = n_bytes // 4
        h_pin = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
        h_pin.fill_(1.0)
        d = torch.empty(n_elems, dtype=torch.float32, device=device)
        reps = 1 if kb >= 16384 else (20 if kb >= 256 else 100)
        iters = 10 if kb >= 65536 else 25

        # H2D pinned
        for _ in range(3):
            d.copy_(h_pin, non_blocking=True)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            for _ in range(reps):
                d.copy_(h_pin, non_blocking=True)
        torch.musa.synchronize(device)
        h2d_sec = (time.perf_counter() - t0) / (iters * reps)

        # D2H pinned
        for _ in range(3):
            h_pin.copy_(d, non_blocking=True)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            for _ in range(reps):
                h_pin.copy_(d, non_blocking=True)
        torch.musa.synchronize(device)
        d2h_sec = (time.perf_counter() - t0) / (iters * reps)

        contiguous.append(
            {
                "size_kb": kb,
                "h2d_pinned_gbs": round(n_bytes / h2d_sec / 1e9, 2),
                "d2h_pinned_gbs": round(n_bytes / d2h_sec / 1e9, 2),
                "h2d_us": round(h2d_sec * 1e6, 2),
                "d2h_us": round(d2h_sec * 1e6, 2),
            }
        )
        del h_pin, d
        torch.musa.empty_cache()

    # Scattered small-page vs GPU gather + single contiguous DMA (KV-cache offload scenario)
    scattered = []
    total_bytes = 32 * 1024 * 1024  # 32 MB total transfer
    for page_kb in [16, 32, 64, 128, 256, 1024]:
        page_bytes = page_kb * 1024
        n_pages = total_bytes // page_bytes
        page_elems = page_bytes // 2  # bf16
        # Create pool of 2x pages on GPU, pick strided non-contiguous indices
        d_pool = torch.empty((n_pages * 2, page_elems), dtype=torch.bfloat16, device=device)
        idx = torch.arange(0, n_pages * 2, 2, device=device)
        h_pages = [torch.empty(page_elems, dtype=torch.bfloat16, pin_memory=True) for _ in range(n_pages)]
        h_contig = torch.empty((n_pages, page_elems), dtype=torch.bfloat16, pin_memory=True)
        d_staging = torch.empty((n_pages, page_elems), dtype=torch.bfloat16, device=device)

        # 1. Scattered per-page D2H copies
        for p in range(min(8, n_pages)):
            h_pages[p].copy_(d_pool[p * 2], non_blocking=True)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            for p in range(n_pages):
                h_pages[p].copy_(d_pool[p * 2], non_blocking=True)
            torch.musa.synchronize(device)
        scat_sec = (time.perf_counter() - t0) / iters

        # 2. GPU gather into contiguous staging + single contiguous D2H DMA
        for _ in range(3):
            torch.index_select(d_pool, 0, idx, out=d_staging)
            h_contig.copy_(d_staging, non_blocking=True)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            torch.index_select(d_pool, 0, idx, out=d_staging)
            h_contig.copy_(d_staging, non_blocking=True)
            torch.musa.synchronize(device)
        gather_sec = (time.perf_counter() - t0) / iters

        scat_bw = round(total_bytes / scat_sec / 1e9, 2)
        gather_bw = round(total_bytes / gather_sec / 1e9, 2)
        scattered.append(
            {
                "page_kb": page_kb,
                "n_pages": n_pages,
                "total_mb": total_bytes // (1024 * 1024),
                "scattered_d2h_gbs": scat_bw,
                "gather_plus_contig_d2h_gbs": gather_bw,
                "speedup": round(gather_bw / max(scat_bw, 1e-6), 2),
            }
        )
        del d_pool, idx, h_pages, h_contig, d_staging
        torch.musa.empty_cache()

    return {"contiguous_pinned": contiguous, "scattered_vs_gather_d2h": scattered}


def run_mccl_test(binary: str, n_gpus: int, min_b: str = "4K", max_b: str = "256M") -> list[dict]:
    """Run /usr/local/musa/mccl_test/* and parse size, latency (us), algbw, busbw."""
    cmd = [f"/usr/local/musa/mccl_test/{binary}", "-b", min_b, "-e", max_b, "-f", "2", "-g", str(n_gpus), "-d", "bfloat16", "-n", "20", "-w", "5"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180, check=False)
    rows = []
    # Match rows: size count type redop root time algbw busbw ...
    pat = re.compile(r"^\s*(\d+)\s+(\d+)\s+\w+\s+\S+\s+\S+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+")
    pat_no_redop = re.compile(r"^\s*(\d+)\s+(\d+)\s+\w+\s+\S+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+")
    for line in p.stdout.splitlines():
        m = pat.match(line)
        if not m:
            m = pat_no_redop.match(line)
        if m:
            rows.append(
                {
                    "size_bytes": int(m.group(1)),
                    "out_of_place_us": float(m.group(3)),
                    "out_of_place_algbw_gbs": float(m.group(4)),
                    "out_of_place_busbw_gbs": float(m.group(5)),
                }
            )
    if not rows:
        print(f"  [WARN] {binary} -g {n_gpus} parsed 0 rows; tail:\n" + "\n".join(p.stdout.splitlines()[-10:]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase1_comm_and_pcie.json")
    args = parser.parse_args()

    print("=== 1. 8x8 Pairwise P2P Bandwidth Matrix (64 MB) ===")
    p2p = bench_p2p_matrix(size_mb=64, iters=15)
    print(f"  Intra-switch (0-3, 4-7) avg: {p2p['intra_group_0_3_and_4_7_avg_gbs']} GB/s")
    print(f"  Cross-bridge (0-3 <-> 4-7) avg: {p2p['cross_group_0_3_to_4_7_avg_gbs']} GB/s")

    print("\n=== 2. PCIe H2D/D2H Contiguous & Scattered-vs-Gather DMA ===")
    pcie = bench_pcie_dma("musa:0")
    for r in pcie["contiguous_pinned"]:
        print(f"  {r['size_kb']:6d} KB | H2D={r['h2d_pinned_gbs']:6.2f} GB/s | D2H={r['d2h_pinned_gbs']:6.2f} GB/s")
    print("  --- Scattered vs GPU Gather + Contiguous D2H (32 MB total) ---")
    for r in pcie["scattered_vs_gather_d2h"]:
        print(
            f"  page={r['page_kb']:4d} KB ({r['n_pages']:4d} pages) | scattered={r['scattered_d2h_gbs']:5.2f} GB/s "
            f"| gather+DMA={r['gather_plus_contig_d2h_gbs']:5.2f} GB/s | speedup={r['speedup']:5.2f}x"
        )

    print("\n=== 3. MCCL Collective Sweep (2 / 4 / 8 GPUs, BF16) ===")
    mccl = {}
    for op in ("all_reduce_perf", "all_gather_perf", "reduce_scatter_perf", "alltoall_perf"):
        mccl[op] = {}
        for ng in (2, 4, 8):
            print(f"  Running {op} -g {ng} ...", flush=True)
            rows = run_mccl_test(op, ng)
            mccl[op][f"{ng}gpu"] = rows
            if rows:
                peak_bus = max(r["out_of_place_busbw_gbs"] for r in rows)
                lat_4k = rows[0]["out_of_place_us"]
                print(f"    -> 4KB lat={lat_4k:.1f} us | peak busbw={peak_bus:.2f} GB/s", flush=True)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "p2p_matrix": p2p,
        "pcie_dma": pcie,
        "mccl": mccl,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
