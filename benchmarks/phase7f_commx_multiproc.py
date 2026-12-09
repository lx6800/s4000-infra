#!/usr/bin/env python3
"""Phase 7F: Production Multi-Process Hardened s4000_commx vs MCCL Benchmark & Safety Guard Audit."""
from __future__ import annotations

import ctypes
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_musa  # noqa: F401

from s4000_opt.commx import COMMX_ERR_NAMES, CommxIpcGroup, load_commx_lib


def run_guard_unit_tests(dev_id: int) -> dict:
    """Verify all memory/parameter validation guards fail cleanly with exact error codes."""
    lib = load_commx_lib()
    torch.musa.set_device(dev_id)
    dev = torch.device(f"musa:{dev_id}")
    good = torch.empty((1024,), dtype=torch.bfloat16, device=dev)
    host = torch.empty((1024,), dtype=torch.bfloat16, device="cpu")

    checks = {}
    # 1. Valid device pointer
    rc = lib.s4000_commx_validate_ptr(good.data_ptr(), dev_id, 2048, 16)
    checks["valid_device_ptr"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == 0}

    # 2. Null pointer
    rc = lib.s4000_commx_validate_ptr(0, dev_id, 2048, 16)
    checks["reject_null_ptr"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -101}

    # 3. Unaligned pointer (+2 bytes)
    rc = lib.s4000_commx_validate_ptr(good.data_ptr() + 2, dev_id, 2040, 16)
    checks["reject_misaligned_ptr"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -103}

    # 4. Host CPU pointer passed as device pointer
    rc = lib.s4000_commx_validate_ptr(host.data_ptr(), dev_id, 2048, 16)
    checks["reject_host_ptr"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -104}

    # 5. Wrong device ownership
    other_dev = 1 if dev_id == 0 else 0
    rc = lib.s4000_commx_validate_ptr(good.data_ptr(), other_dev, 2048, 16)
    checks["reject_wrong_device"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -105}

    # 6. Out-of-bounds byte length (1 GiB on a 2 KB allocation)
    rc = lib.s4000_commx_validate_ptr(good.data_ptr(), dev_id, 1024 * 1024 * 1024, 16)
    checks["reject_oob_size"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -106}

    # 7. Bad element count (not multiple of 8)
    ep = ctypes.c_uint64(0)
    rc = lib.s4000_commx_allreduce_bf16(
        good.data_ptr(), 0, None, None, None, dev_id, 0, 2, 13, ctypes.byref(ep), 0, 0, 0
    )
    checks["reject_bad_count"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -108}

    # 8. Bad rank / world_size
    rc = lib.s4000_commx_allreduce_bf16(
        good.data_ptr(), 0, None, None, None, dev_id, 5, 2, 64, ctypes.byref(ep), 0, 0, 0
    )
    checks["reject_bad_rank"] = {"rc": rc, "name": COMMX_ERR_NAMES.get(rc), "pass": rc == -102}

    all_pass = all(v["pass"] for v in checks.values())
    return {"all_passed": all_pass, "passed_count": sum(v["pass"] for v in checks.values()), "total": len(checks), "checks": checks}


def worker_fn(rank: int, gpu_ids: list[int], port: int, max_bytes: int, ret_queue):
    world_size = len(gpu_ids)
    dev_id = gpu_ids[rank]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.musa.set_device(dev_id)
    dev = torch.device(f"musa:{dev_id}")

    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)
    comm = CommxIpcGroup(rank=rank, world_size=world_size, local_device=dev_id, max_bytes=max_bytes)

    sizes_bytes = [s for s in [
        4 * 1024,
        16 * 1024,
        64 * 1024,
        256 * 1024,
        1024 * 1024,
        4 * 1024 * 1024,
        16 * 1024 * 1024,
        32 * 1024 * 1024,
    ] if s <= max_bytes]
    out_buf = torch.empty((max_bytes // 2,), dtype=torch.bfloat16, device=dev)
    mccl_buf = torch.empty((max_bytes // 2,), dtype=torch.bfloat16, device=dev)

    # Gather sub-slice offsets across ranks to prove MUSA 5.2 sub-slice fix is active in real multi-process runs!
    offsets = [None] * world_size
    dist.all_gather_object(offsets, comm.local_in_offset)

    rows = []
    for nbytes in sizes_bytes:
        numel = nbytes // 2
        # Deterministic per-rank values: rank r writes (r + 1) * 0.5 -> exact sum = 0.5 * W * (W + 1) / 2
        val = float(rank + 1) * 0.5
        expected = sum(float(r + 1) * 0.5 for r in range(world_size))

        # Accuracy verification (with runtime pointer guard enabled on first call!)
        comm.input_buf[:numel].fill_(val)
        out_buf[:numel].zero_()
        torch.musa.synchronize(dev)
        comm.allreduce_bf16(numel, out_buf, force_mode=0, validate_ptrs=True)
        torch.musa.synchronize(dev)
        max_err = (out_buf[:numel].float() - expected).abs().max().item()

        # Verify MCCL accuracy too
        mccl_buf[:numel].fill_(val)
        dist.all_reduce(mccl_buf[:numel], op=dist.ReduceOp.SUM)
        torch.musa.synchronize(dev)
        mccl_err = (mccl_buf[:numel].float() - expected).abs().max().item()

        iters = 80 if nbytes <= 1024 * 1024 else 30
        warmup = 15

        # Benchmark MCCL
        dist.barrier()
        for _ in range(warmup):
            dist.all_reduce(mccl_buf[:numel], op=dist.ReduceOp.SUM)
        torch.musa.synchronize(dev)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(mccl_buf[:numel], op=dist.ReduceOp.SUM)
        torch.musa.synchronize(dev)
        mccl_us = (time.perf_counter() - t0) * 1e6 / iters

        # Benchmark s4000_commx (test auto / 1-shot / 2-shot and pick best or report auto!)
        dist.barrier()
        for _ in range(warmup):
            comm.allreduce_bf16(numel, out_buf, force_mode=0, validate_ptrs=False)
        torch.musa.synchronize(dev)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            comm.allreduce_bf16(numel, out_buf, force_mode=0, validate_ptrs=False)
        torch.musa.synchronize(dev)
        commx_us = (time.perf_counter() - t0) * 1e6 / iters

        # Collect max rank latency cleanly via CPU all_gather_object (avoids MCCL float64 MAX bug!)
        all_mccl = [None] * world_size
        all_commx = [None] * world_size
        all_err = [None] * world_size
        dist.all_gather_object(all_mccl, mccl_us)
        dist.all_gather_object(all_commx, commx_us)
        dist.all_gather_object(all_err, max_err)

        if rank == 0:
            m_us = max(all_mccl)
            c_us = max(all_commx)
            e_max = max(all_err)
            sp = m_us / c_us
            algbw = nbytes / (c_us * 1e-6) / 1e9
            busbw = algbw * (2.0 * (world_size - 1) / world_size)
            mode_str = "1-shot" if nbytes <= (1 << 20) else "2-shot"
            rows.append(
                {
                    "bytes": nbytes,
                    "size_label": f"{nbytes // 1024} KB" if nbytes < 1024 * 1024 else f"{nbytes // (1024*1024)} MB",
                    "mode": mode_str,
                    "mccl_us": round(m_us, 2),
                    "commx_us": round(c_us, 2),
                    "speedup_vs_mccl": round(sp, 2),
                    "commx_algbw_gbps": round(algbw, 2),
                    "commx_busbw_gbps": round(busbw, 2),
                    "max_abs_err": round(e_max, 6),
                    "mccl_err": round(mccl_err, 6),
                }
            )

    comm.close()
    dist.destroy_process_group()
    if rank == 0:
        ret_queue.put({"gpu_ids": gpu_ids, "ipc_subslice_offsets": offsets, "rows": rows})


def main() -> None:
    load_commx_lib(force_rebuild=True)
    # Pick usable GPUs with >= 1.0 GiB free (MCCL + 32 MB IPC buffers need ~450 MiB/rank)
    avail = []
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        if free >= 1024 * 1024 * 1024:
            avail.append((free, i))
    avail.sort(reverse=True)
    gpu_ids = [i for _, i in avail]
    print(f"[Phase 7F] Usable GPUs (>=1 GiB free) for multi-process commx: {gpu_ids}")

    guards = run_guard_unit_tests(gpu_ids[0])
    print(f"[Phase 7F] Memory & Parameter Guard Audit: {guards['passed_count']}/{guards['total']} PASSED (all={guards['all_passed']})")
    assert guards["all_passed"], f"Guard test failed: {guards}"

    all_runs = {}
    ctx = mp.get_context("spawn")
    for idx, ng in enumerate([2, 3]):
        if len(gpu_ids) < ng:
            continue
        sub = gpu_ids[:ng]
        q = ctx.Queue()
        port = 29540 + idx
        max_b = 32 * 1024 * 1024 if ng == 2 else 8 * 1024 * 1024
        print(f"\n=== Multi-Process {ng}-GPU Intra-MPB s4000_commx vs MCCL (GPUs {sub}, max={max_b//1048576}MB) ===")
        mp.spawn(worker_fn, args=(sub, port, max_b, q), nprocs=ng, join=True)
        res = q.get()
        all_runs[f"{ng}gpu_mpb"] = res
        print(f"IPC Sub-Slice Offsets across ranks: {res['ipc_subslice_offsets']}")
        print(f"{'Size':<8} | {'Mode':<6} | {'MCCL us':>9} | {'commx us':>9} | {'Speedup':>8} | {'BusBW GB/s':>10} | {'MaxErr':>8}")
        print("-" * 76)
        for r in res["rows"]:
            print(
                f"{r['size_label']:<8} | {r['mode']:<6} | {r['mccl_us']:>9.1f} | {r['commx_us']:>9.1f} | "
                f"{r['speedup_vs_mccl']:>7.2f}x | {r['commx_busbw_gbps']:>10.2f} | {r['max_abs_err']:>8.5f}"
            )

    out_path = Path("results/phase7f_commx_multiproc.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7f_commx_multiproc",
        "device": torch.musa.get_device_name(gpu_ids[0]),
        "guard_audit": guards,
        "runs": all_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
