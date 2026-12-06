#!/usr/bin/env python3
"""Phase 1 Microbenchmark: PyTorch MCCL Collective Sweep (2 / 4-MPB / 4-Cross / 8 GPUs, BF16)."""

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


SIZES_KB = [4, 16, 64, 256, 1024, 4096, 16384, 65536, 131072]


def _worker(rank: int, world_size: int, device_ids: list[int], port: int, out_q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dev_id = device_ids[rank]
    torch.musa.set_device(dev_id)
    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)
    device = f"musa:{dev_id}"

    ops_out: dict[str, list[dict]] = {
        "all_reduce": [],
        "all_gather": [],
        "reduce_scatter": [],
        "all_to_all": [],
    }

    for kb in SIZES_KB:
        n_bytes = kb * 1024
        # Make divisible by world_size * 2 bytes (bf16)
        chunk_elems = max(1, (n_bytes // 2) // world_size)
        total_elems = chunk_elems * world_size
        actual_bytes = total_elems * 2

        iters = 30 if kb <= 4096 else (15 if kb <= 65536 else 8)
        warmup = 5

        # 1. AllReduce
        buf = torch.ones(total_elems, dtype=torch.bfloat16, device=device)
        for _ in range(warmup):
            dist.all_reduce(buf)
        torch.musa.synchronize(dev_id)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(buf)
        torch.musa.synchronize(dev_id)
        dt = (time.perf_counter() - t0) / iters
        algbw = actual_bytes / dt / 1e9
        busbw = algbw * (2.0 * (world_size - 1) / world_size)
        if rank == 0:
            ops_out["all_reduce"].append(
                {
                    "size_kb": kb,
                    "bytes": actual_bytes,
                    "latency_us": round(dt * 1e6, 2),
                    "algbw_gbs": round(algbw, 2),
                    "busbw_gbs": round(busbw, 2),
                }
            )
        del buf

        # 2. AllGather (output size = actual_bytes)
        inp = torch.ones(chunk_elems, dtype=torch.bfloat16, device=device)
        out = torch.empty(total_elems, dtype=torch.bfloat16, device=device)
        for _ in range(warmup):
            dist.all_gather_into_tensor(out, inp)
        torch.musa.synchronize(dev_id)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_gather_into_tensor(out, inp)
        torch.musa.synchronize(dev_id)
        dt = (time.perf_counter() - t0) / iters
        algbw = actual_bytes / dt / 1e9
        busbw = algbw * ((world_size - 1) / world_size)
        if rank == 0:
            ops_out["all_gather"].append(
                {
                    "size_kb": kb,
                    "bytes": actual_bytes,
                    "latency_us": round(dt * 1e6, 2),
                    "algbw_gbs": round(algbw, 2),
                    "busbw_gbs": round(busbw, 2),
                }
            )

        # 3. ReduceScatter (input size = actual_bytes)
        for _ in range(warmup):
            dist.reduce_scatter_tensor(inp, out)
        torch.musa.synchronize(dev_id)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.reduce_scatter_tensor(inp, out)
        torch.musa.synchronize(dev_id)
        dt = (time.perf_counter() - t0) / iters
        algbw = actual_bytes / dt / 1e9
        busbw = algbw * ((world_size - 1) / world_size)
        if rank == 0:
            ops_out["reduce_scatter"].append(
                {
                    "size_kb": kb,
                    "bytes": actual_bytes,
                    "latency_us": round(dt * 1e6, 2),
                    "algbw_gbs": round(algbw, 2),
                    "busbw_gbs": round(busbw, 2),
                }
            )
        del inp, out

        # 4. All-to-All (total buffer per rank = actual_bytes)
        a2a_in = torch.ones(total_elems, dtype=torch.bfloat16, device=device)
        a2a_out = torch.empty_like(a2a_in)
        for _ in range(warmup):
            dist.all_to_all_single(a2a_out, a2a_in)
        torch.musa.synchronize(dev_id)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_to_all_single(a2a_out, a2a_in)
        torch.musa.synchronize(dev_id)
        dt = (time.perf_counter() - t0) / iters
        algbw = actual_bytes / dt / 1e9
        busbw = algbw * ((world_size - 1) / world_size)
        if rank == 0:
            ops_out["all_to_all"].append(
                {
                    "size_kb": kb,
                    "bytes": actual_bytes,
                    "latency_us": round(dt * 1e6, 2),
                    "algbw_gbs": round(algbw, 2),
                    "busbw_gbs": round(busbw, 2),
                }
            )
        del a2a_in, a2a_out
        torch.musa.empty_cache()

    if rank == 0:
        out_q.put(ops_out)
    dist.destroy_process_group()


def run_config(name: str, device_ids: list[int], port: int) -> dict:
    print(f"\n=== MCCL {name} (devices={device_ids}) ===", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_worker, args=(len(device_ids), device_ids, port, q), nprocs=len(device_ids), join=True)
    res = q.get()
    for op, rows in res.items():
        lat4k = rows[0]["latency_us"]
        peak_bus = max(r["busbw_gbs"] for r in rows)
        peak_alg = max(r["algbw_gbs"] for r in rows)
        print(f"  {op:15s}: 4KB={lat4k:7.1f} us | peak algbw={peak_alg:6.2f} GB/s | peak busbw={peak_bus:6.2f} GB/s", flush=True)
    return {"device_ids": device_ids, "ops": res}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase1_mccl.json")
    args = parser.parse_args()

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dtype": "bfloat16",
        "configs": {
            "2gpu_intra_mpb": run_config("2GPU intra-switch (MPB)", [4, 5], 29701),
            "2gpu_cross_node": run_config("2GPU cross-bridge (NODE)", [0, 4], 29702),
            "4gpu_intra_mpb": run_config("4GPU intra-switch (MPB)", [4, 5, 6, 7], 29703),
            "8gpu_full": run_config("8GPU full node (MPB+NODE)", list(range(8)), 29704),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
