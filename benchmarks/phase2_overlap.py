#!/usr/bin/env python3
"""Phase 2 Audit: Multi-Stream Compute-Communication Overlap on MTT S4000 (mp_22).

Tests:
  1. PCIe Async H2D / D2H DMA + Heavy BF16 GEMM concurrent overlap (single card).
  2. Intra-node MCCL AllReduce + Heavy BF16 GEMM concurrent overlap (4-GPU MPB & 8-GPU MPB+NODE).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_musa  # noqa: F401


def bench_pcie_gemm_overlap(device: str = "musa:0") -> list[dict]:
    torch.musa.set_device(device)
    s_comp = torch.musa.Stream(device=device)
    s_dma = torch.musa.Stream(device=device)

    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=device)

    dma_mb = 128
    n_elems = (dma_mb * 1024 * 1024) // 2  # bf16
    h_buf = torch.empty(n_elems, dtype=torch.bfloat16, pin_memory=True)
    h_buf.fill_(1.0)
    d_buf = torch.empty(n_elems, dtype=torch.bfloat16, device=device)

    # Warmup
    for _ in range(5):
        torch.matmul(a, b, out=c)
        d_buf.copy_(h_buf, non_blocking=True)
        h_buf.copy_(d_buf, non_blocking=True)
    torch.musa.synchronize(device)

    iters = 20
    # Solo GEMM
    t0 = time.perf_counter()
    with torch.musa.stream(s_comp):
        for _ in range(iters):
            torch.matmul(a, b, out=c)
    torch.musa.synchronize(device)
    t_gemm_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    for direction in ("h2d", "d2h"):
        def do_dma():
            if direction == "h2d":
                d_buf.copy_(h_buf, non_blocking=True)
            else:
                h_buf.copy_(d_buf, non_blocking=True)

        # Calibrate DMA reps so DMA time is close to GEMM time
        t0 = time.perf_counter()
        with torch.musa.stream(s_dma):
            for _ in range(4):
                do_dma()
        torch.musa.synchronize(device)
        one_dma_ms = (time.perf_counter() - t0) * 1000.0 / 4.0
        dma_reps = max(2, int(round(t_gemm_ms / max(one_dma_ms, 0.1))))

        # Solo DMA
        t0 = time.perf_counter()
        with torch.musa.stream(s_dma):
            for _ in range(dma_reps):
                do_dma()
        torch.musa.synchronize(device)
        t_dma_ms = (time.perf_counter() - t0) * 1000.0

        # Concurrent GEMM + DMA on separate streams
        t0 = time.perf_counter()
        with torch.musa.stream(s_comp):
            for _ in range(iters):
                torch.matmul(a, b, out=c)
        with torch.musa.stream(s_dma):
            for _ in range(dma_reps):
                do_dma()
        torch.musa.synchronize(device)
        t_conc_ms = (time.perf_counter() - t0) * 1000.0

        ideal_ms = max(t_gemm_ms, t_dma_ms)
        serial_ms = t_gemm_ms + t_dma_ms
        overlap_eff = (serial_ms - t_conc_ms) / max(min(t_gemm_ms, t_dma_ms), 1e-6)
        slowdown_vs_ideal = t_conc_ms / max(ideal_ms, 1e-6)

        row = {
            "mode": f"gemm_4096_bf16 + pcie_{direction}_{dma_mb}MB",
            "gemm_iters": iters,
            "dma_reps": dma_reps,
            "solo_gemm_ms": round(t_gemm_ms, 2),
            "solo_dma_ms": round(t_dma_ms, 2),
            "serial_sum_ms": round(serial_ms, 2),
            "concurrent_ms": round(t_conc_ms, 2),
            "overlap_efficiency_pct": round(overlap_eff * 100.0, 1),
            "slowdown_vs_ideal": round(slowdown_vs_ideal, 3),
        }
        results.append(row)
        print(
            f"  [PCIe {direction.upper()}] solo_gemm={row['solo_gemm_ms']} ms | solo_dma={row['solo_dma_ms']} ms "
            f"| concurrent={row['concurrent_ms']} ms | overlap={row['overlap_efficiency_pct']}% "
            f"(vs ideal {row['slowdown_vs_ideal']}x)",
            flush=True,
        )

    del a, b, c, h_buf, d_buf
    torch.musa.empty_cache()
    return results


def _mccl_overlap_worker(rank: int, world_size: int, device_ids: list[int], port: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dev_id = device_ids[rank]
    torch.musa.set_device(dev_id)
    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)

    device = f"musa:{dev_id}"
    s_comp = torch.musa.Stream(device=device)
    s_comm = torch.musa.Stream(device=device)

    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    c = torch.empty((4096, 4096), dtype=torch.bfloat16, device=device)

    rows = []
    for comm_mb in (16, 64):
        n_elems = (comm_mb * 1024 * 1024) // 2
        comm_buf = torch.ones(n_elems, dtype=torch.bfloat16, device=device)

        # Warmup
        for _ in range(3):
            with torch.musa.stream(s_comp):
                torch.matmul(a, b, out=c)
            with torch.musa.stream(s_comm):
                dist.all_reduce(comm_buf)
        torch.musa.synchronize(dev_id)
        dist.barrier()

        gemm_iters = 20
        comm_iters = 10

        # Solo GEMM
        dist.barrier()
        torch.musa.synchronize(dev_id)
        t0 = time.perf_counter()
        with torch.musa.stream(s_comp):
            for _ in range(gemm_iters):
                torch.matmul(a, b, out=c)
        torch.musa.synchronize(dev_id)
        t_gemm_ms = (time.perf_counter() - t0) * 1000.0

        # Solo AllReduce
        dist.barrier()
        torch.musa.synchronize(dev_id)
        t0 = time.perf_counter()
        with torch.musa.stream(s_comm):
            for _ in range(comm_iters):
                dist.all_reduce(comm_buf)
        torch.musa.synchronize(dev_id)
        t_comm_ms = (time.perf_counter() - t0) * 1000.0

        # Concurrent GEMM + AllReduce
        dist.barrier()
        torch.musa.synchronize(dev_id)
        t0 = time.perf_counter()
        with torch.musa.stream(s_comp):
            for _ in range(gemm_iters):
                torch.matmul(a, b, out=c)
        with torch.musa.stream(s_comm):
            for _ in range(comm_iters):
                dist.all_reduce(comm_buf)
        torch.musa.synchronize(dev_id)
        t_conc_ms = (time.perf_counter() - t0) * 1000.0

        # Gather exact per-rank wall-clock ms on CPU (avoids MCCL float64 ReduceOp.MAX anomaly)
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (t_gemm_ms, t_comm_ms, t_conc_ms))
        tg = max(x[0] for x in gathered)
        tc = max(x[1] for x in gathered)
        tboth = max(x[2] for x in gathered)
        serial_ms = tg + tc
        ideal_ms = max(tg, tc)
        overlap_eff = (serial_ms - tboth) / max(min(tg, tc), 1e-6)

        if rank == 0:
            rows.append(
                {
                    "world_size": world_size,
                    "device_ids": device_ids,
                    "comm_mb": comm_mb,
                    "gemm_iters": gemm_iters,
                    "comm_iters": comm_iters,
                    "solo_gemm_ms": round(tg, 2),
                    "solo_allreduce_ms": round(tc, 2),
                    "serial_sum_ms": round(serial_ms, 2),
                    "concurrent_ms": round(tboth, 2),
                    "overlap_efficiency_pct": round(overlap_eff * 100.0, 1),
                    "slowdown_vs_ideal": round(tboth / max(ideal_ms, 1e-6), 3),
                }
            )
        del comm_buf
        torch.musa.empty_cache()

    if rank == 0:
        out_queue.put(rows)
    dist.destroy_process_group()


def bench_mccl_gemm_overlap(device_ids: list[int], port: int) -> list[dict]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        _mccl_overlap_worker,
        args=(len(device_ids), device_ids, port, q),
        nprocs=len(device_ids),
        join=True,
    )
    rows = q.get()
    for r in rows:
        print(
            f"  [MCCL {r['world_size']}GPU {r['comm_mb']}MB] solo_gemm={r['solo_gemm_ms']} ms "
            f"| solo_ar={r['solo_allreduce_ms']} ms | concurrent={r['concurrent_ms']} ms "
            f"| overlap={r['overlap_efficiency_pct']}% (vs ideal {r['slowdown_vs_ideal']}x)",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase2_overlap.json")
    args = parser.parse_args()

    print("=== 1. PCIe DMA + BF16 GEMM Overlap (musa:0) ===")
    pcie_rows = bench_pcie_gemm_overlap("musa:0")

    print("\n=== 2. Intra-Switch 4-GPU MCCL AllReduce + BF16 GEMM Overlap (GPUs 4,5,6,7) ===")
    mccl_4 = bench_mccl_gemm_overlap([4, 5, 6, 7], port=29611)

    print("\n=== 3. Full 8-GPU MCCL AllReduce + BF16 GEMM Overlap (GPUs 0..7) ===")
    mccl_8 = bench_mccl_gemm_overlap(list(range(8)), port=29612)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pcie_dma_gemm_overlap": pcie_rows,
        "mccl_gemm_overlap_4gpu_intra_mpb": mccl_4,
        "mccl_gemm_overlap_8gpu_full": mccl_8,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
