#!/usr/bin/env python3
"""Probe MCCL AllReduce P2P vs SHM env tuning on 8xMTT S4000 PCIe topology."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_musa  # noqa: F401


def _probe_worker(rank: int, world_size: int, device_ids: list[int], port: int, env_extra: dict, q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    for k, v in env_extra.items():
        os.environ[k] = v
    dev = device_ids[rank]
    torch.musa.set_device(dev)
    dist.init_process_group("mccl", rank=rank, world_size=world_size)
    buf = torch.ones((32 * 1024 * 1024,), dtype=torch.bfloat16, device=f"musa:{dev}")
    for _ in range(3):
        dist.all_reduce(buf)
    torch.musa.synchronize(dev)
    dist.barrier()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        dist.all_reduce(buf)
    torch.musa.synchronize(dev)
    dt = (time.perf_counter() - t0) / iters
    algbw = (64 * 1024 * 1024) / dt / 1e9
    busbw = algbw * (2.0 * (world_size - 1) / world_size)
    if rank == 0:
        q.put((round(dt * 1000, 2), round(algbw, 2), round(busbw, 2)))
    dist.destroy_process_group()


def main() -> None:
    cases = [
        ("4GPU default", [4, 5, 6, 7], 29801, {}),
        ("4GPU MCCL_P2P_LEVEL=SYS", [4, 5, 6, 7], 29802, {"MCCL_P2P_LEVEL": "SYS"}),
        ("4GPU MCCL_P2P_LEVEL=5", [4, 5, 6, 7], 29803, {"MCCL_P2P_LEVEL": "5"}),
        ("4GPU MCCL_SHM_DISABLE=1", [4, 5, 6, 7], 29804, {"MCCL_SHM_DISABLE": "1"}),
        ("4GPU P2P_LEVEL=SYS+SHM=0", [4, 5, 6, 7], 29805, {"MCCL_P2P_LEVEL": "SYS", "MCCL_SHM_DISABLE": "1"}),
        ("8GPU default", list(range(8)), 29806, {}),
        ("8GPU MCCL_P2P_LEVEL=SYS", list(range(8)), 29807, {"MCCL_P2P_LEVEL": "SYS"}),
        ("8GPU MCCL_SHM_DISABLE=1", list(range(8)), 29808, {"MCCL_SHM_DISABLE": "1"}),
    ]
    rows = []
    for label, dev_ids, port, extra in cases:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        try:
            mp.spawn(_probe_worker, args=(len(dev_ids), dev_ids, port, extra, q), nprocs=len(dev_ids), join=True)
            ms, alg, bus = q.get()
            row = {"label": label, "env": extra, "gpus": len(dev_ids), "ms": ms, "algbw_gbs": alg, "busbw_gbs": bus}
            rows.append(row)
            print(f"  {label:28s}: 64MB AR = {ms:6.2f} ms | algbw={alg:6.2f} GB/s | busbw={bus:6.2f} GB/s", flush=True)
        except Exception as e:
            rows.append({"label": label, "env": extra, "gpus": len(dev_ids), "error": str(e)[:120]})
            print(f"  {label:28s}: FAILED ({e})", flush=True)

    Path("results/phase1_mccl_p2p_probe.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
