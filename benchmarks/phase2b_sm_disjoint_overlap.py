#!/usr/bin/env python3
"""Phase 2B: SM-Disjoint Compute + MCCL AllReduce Overlap Test on MTT S4000 (56 MPs).

Uses a native mp_22 compute kernel with explicit grid size (num_blocks = 16..56 MPs)
running concurrently with 4-GPU MCCL AllReduce to test whether leaving MPs free
for MCCL breaks the ~2-3% default serialization wall.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_musa  # noqa: F401


KERNEL_MU = r"""
#include <musa_runtime.h>
#include <stdint.h>

// Heavy FMA compute-bound kernel with explicit CTA count (1 CTA per target MP)
__global__ void bounded_mp_fma_kernel(float* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0001f + (tid & 255) * 1e-4f;
    float b = 0.9999f;
    float c = 0.0001f;
    float d = 1.0002f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        d = fmaf(d, a, b);
        c = fmaf(c, d, a);
        b = fmaf(b, c, d);
    }
    if (tid < 65536) {
        out[tid] = a + b + c + d;
    }
}

extern "C" int s4000_launch_bounded_mp_compute(void* out, int num_blocks, int iters, void* stream) {
    bounded_mp_fma_kernel<<<num_blocks, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<float*>(out), iters
    );
    return static_cast<int>(musaGetLastError());
}
"""


def build_so() -> str:
    src = Path("s4000_opt/csrc/s4000_sm_disjoint.mu")
    so = Path("s4000_opt/csrc/lib_s4000_sm_disjoint.so")
    src.write_text(KERNEL_MU, encoding="utf-8")
    subprocess.run(
        ["/usr/local/musa/bin/mcc", "--offload-arch=mp_22", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)],
        check=True,
    )
    return str(so.resolve())


def _worker(rank: int, world_size: int, device_ids: list[int], so_path: str, port: int, out_q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dev_id = device_ids[rank]
    torch.musa.set_device(dev_id)
    dist.init_process_group("mccl", rank=rank, world_size=world_size)
    dev = f"musa:{dev_id}"

    lib = ctypes.CDLL(so_path)
    lib.s4000_launch_bounded_mp_compute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.s4000_launch_bounded_mp_compute.restype = ctypes.c_int

    s_comp = torch.musa.Stream(device=dev)
    s_comm = torch.musa.Stream(device=dev)
    out_buf = torch.empty(65536, dtype=torch.float32, device=dev)
    comm_buf = torch.ones((16 * 1024 * 1024,), dtype=torch.bfloat16, device=dev)  # 32 MB

    # Warmup
    for _ in range(3):
        lib.s4000_launch_bounded_mp_compute(out_buf.data_ptr(), 32, 10000, s_comp.musa_stream)
        with torch.musa.stream(s_comm):
            dist.all_reduce(comm_buf)
    torch.musa.synchronize(dev_id)
    dist.barrier()

    # Calibrate solo comm time (6 x 32MB AR)
    comm_iters = 6
    dist.barrier()
    t0 = time.perf_counter()
    with torch.musa.stream(s_comm):
        for _ in range(comm_iters):
            dist.all_reduce(comm_buf)
    torch.musa.synchronize(dev_id)
    t_comm_local = (time.perf_counter() - t0) * 1000.0

    rows = []
    # Sweep active compute CTAs from 16 to 112 (56 MPs total -> 16..48 leaves MPs free, 56/112 saturates all MPs)
    for num_blocks in (16, 28, 40, 48, 56, 112):
        fma_iters = 1200000  # ~30-40ms of compute
        # Solo compute
        dist.barrier()
        t0 = time.perf_counter()
        lib.s4000_launch_bounded_mp_compute(out_buf.data_ptr(), num_blocks, fma_iters, s_comp.musa_stream)
        torch.musa.synchronize(dev_id)
        t_comp_local = (time.perf_counter() - t0) * 1000.0

        # Concurrent compute + MCCL AllReduce
        dist.barrier()
        t0 = time.perf_counter()
        lib.s4000_launch_bounded_mp_compute(out_buf.data_ptr(), num_blocks, fma_iters, s_comp.musa_stream)
        with torch.musa.stream(s_comm):
            for _ in range(comm_iters):
                dist.all_reduce(comm_buf)
        torch.musa.synchronize(dev_id)
        t_conc_local = (time.perf_counter() - t0) * 1000.0

        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (t_comp_local, t_comm_local, t_conc_local))
        tg = max(x[0] for x in gathered)
        tc = max(x[1] for x in gathered)
        tb = max(x[2] for x in gathered)
        overlap_pct = (tg + tc - tb) / max(min(tg, tc), 1e-6) * 100.0
        if rank == 0:
            rows.append(
                {
                    "num_compute_ctas": num_blocks,
                    "free_mps_approx": max(0, 56 - num_blocks),
                    "solo_compute_ms": round(tg, 2),
                    "solo_mccl_32mb_x6_ms": round(tc, 2),
                    "concurrent_ms": round(tb, 2),
                    "overlap_efficiency_pct": round(overlap_pct, 1),
                    "speedup_vs_serial": round((tg + tc) / max(tb, 1e-6), 3),
                }
            )

    if rank == 0:
        out_q.put(rows)
    dist.destroy_process_group()


def main() -> None:
    so_path = build_so()
    dev_ids = [4, 5, 6, 7]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    print("=== Phase 2B: SM-Disjoint Bounded-CTA Compute + 4-GPU MCCL AllReduce (56 MPs) ===", flush=True)
    mp.spawn(_worker, args=(len(dev_ids), dev_ids, so_path, 29855, q), nprocs=len(dev_ids), join=True)
    rows = q.get()
    for r in rows:
        print(
            f"  CTAs={r['num_compute_ctas']:3d} (free~{r['free_mps_approx']:2d} MPs) | comp={r['solo_compute_ms']:6.2f} ms "
            f"| comm={r['solo_mccl_32mb_x6_ms']:6.2f} ms | conc={r['concurrent_ms']:6.2f} ms "
            f"| overlap={r['overlap_efficiency_pct']:6.1f}% ({r['speedup_vs_serial']:.3f}x vs serial)",
            flush=True,
        )
    Path("results/phase2b_sm_disjoint_overlap.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("Saved to results/phase2b_sm_disjoint_overlap.json")


if __name__ == "__main__":
    main()
