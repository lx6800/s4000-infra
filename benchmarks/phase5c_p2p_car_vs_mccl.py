#!/usr/bin/env python3
"""Phase 5C Benchmark: Native mp_22 Custom P2P AllReduce (1-Shot / 2-Shot Kernel / 2-Shot DMA) vs MCCL."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def build_p2p_ar_lib(src_mu: Path, out_so: Path) -> ctypes.CDLL:
    cmd = [
        "/usr/local/musa/bin/mcc",
        "--offload-arch=mp_22",
        "-O3",
        "-fno-fast-math",
        "-shared",
        "-fPIC",
        str(src_mu),
        "-o",
        str(out_so),
    ]
    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out_so))
    lib.s4000_p2p_enable_group.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.s4000_p2p_enable_group.restype = ctypes.c_int
    lib.s4000_p2p_allreduce_1shot_bf16.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int64,
    ]
    lib.s4000_p2p_allreduce_1shot_bf16.restype = ctypes.c_int
    lib.s4000_p2p_allreduce_2shot_bf16.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int,
    ]
    lib.s4000_p2p_allreduce_2shot_bf16.restype = ctypes.c_int
    return lib


def bench_group(lib: ctypes.CDLL, name: str, dev_ids: list[int], mccl_lookup: dict[int, dict]) -> list[dict]:
    w = len(dev_ids)
    c_devs = (ctypes.c_int * w)(*dev_ids)
    rc = lib.s4000_p2p_enable_group(c_devs, w)
    assert rc == 0, f"enable peer access failed rc={rc}"

    streams = [torch.musa.Stream(device=f"musa:{d}") for d in dev_ids]
    c_streams = (ctypes.c_void_p * w)(*[s.musa_stream for s in streams])

    sizes_kb = [4, 16, 64, 256, 1024, 4096, 16384, 65536]
    rows = []
    print(f"\n=== Custom P2P AllReduce vs MCCL: {name} ({dev_ids}) ===", flush=True)
    for kb in sizes_kb:
        n_bytes = kb * 1024
        numel = n_bytes // 2  # bf16
        # Ensure divisible by 8 * w
        align = 8 * w
        numel = ((numel + align - 1) // align) * align
        actual_bytes = numel * 2

        ins = [torch.full((numel,), float(r + 1), dtype=torch.bfloat16, device=f"musa:{d}") for r, d in enumerate(dev_ids)]
        outs = [torch.zeros((numel,), dtype=torch.bfloat16, device=f"musa:{d}") for d in dev_ids]
        c_ins = (ctypes.c_void_p * w)(*[t.data_ptr() for t in ins])
        c_outs = (ctypes.c_void_p * w)(*[t.data_ptr() for t in outs])
        expected_val = float(sum(range(1, w + 1)))

        def sync_all():
            for d in dev_ids:
                torch.musa.synchronize(d)

        iters = 30 if kb <= 4096 else 12
        results_mode = {}
        for mode_name, fn in [
            ("p2p_1shot", lambda: lib.s4000_p2p_allreduce_1shot_bf16(c_devs, c_ins, c_outs, c_streams, w, numel)),
            ("p2p_2shot_kern", lambda: lib.s4000_p2p_allreduce_2shot_bf16(c_devs, c_ins, c_outs, c_streams, w, numel, 0)),
            ("p2p_2shot_dma", lambda: lib.s4000_p2p_allreduce_2shot_bf16(c_devs, c_ins, c_outs, c_streams, w, numel, 1)),
        ]:
            for t in outs:
                t.zero_()
            sync_all()
            for _ in range(3):
                assert fn() == 0
            sync_all()
            # Correctness check on all ranks
            max_err = max(float((t.float() - expected_val).abs().max().item()) for t in outs)
            assert max_err == 0.0, f"{mode_name} correctness failed! max_err={max_err}"

            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            sync_all()
            dt = (time.perf_counter() - t0) / iters
            algbw = actual_bytes / dt / 1e9
            busbw = algbw * (2.0 * (w - 1) / w)
            results_mode[mode_name] = {
                "us": round(dt * 1e6, 2),
                "algbw_gbs": round(algbw, 2),
                "busbw_gbs": round(busbw, 2),
            }

        best_mode = min(results_mode, key=lambda m: results_mode[m]["us"])
        mccl_row = mccl_lookup.get(kb)
        mccl_us = mccl_row["latency_us"] if mccl_row else None
        mccl_bus = mccl_row["busbw_gbs"] if mccl_row else None
        speedup = round(mccl_us / results_mode[best_mode]["us"], 2) if mccl_us else None

        row = {
            "size_kb": kb,
            "bytes": actual_bytes,
            "mccl_us": mccl_us,
            "mccl_busbw_gbs": mccl_bus,
            "best_p2p_mode": best_mode,
            "best_p2p_us": results_mode[best_mode]["us"],
            "best_p2p_busbw_gbs": results_mode[best_mode]["busbw_gbs"],
            "speedup_vs_mccl": speedup,
            "modes": results_mode,
        }
        rows.append(row)
        print(
            f"  {kb:5d} KB | MCCL={mccl_us:8.1f} us ({mccl_bus:5.2f} GB/s) "
            f"| Best P2P ({best_mode:14s})={row['best_p2p_us']:8.1f} us ({row['best_p2p_busbw_gbs']:5.2f} GB/s) "
            f"| speedup={speedup:5.2f}x",
            flush=True,
        )
        del ins, outs
        torch.musa.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase5c_p2p_car_vs_mccl.json")
    args = parser.parse_args()

    mccl_data = json.loads(Path("results/phase1_mccl.json").read_text(encoding="utf-8"))
    def make_lookup(cfg_key: str) -> dict[int, dict]:
        return {r["size_kb"]: r for r in mccl_data["configs"][cfg_key]["ops"]["all_reduce"]}

    lib = build_p2p_ar_lib(
        Path("s4000_opt/csrc/s4000_p2p_allreduce.mu"),
        Path("s4000_opt/csrc/lib_s4000_p2p_ar.so"),
    )

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "2gpu_intra_mpb": bench_group(lib, "2GPU Intra-MPB", [4, 5], make_lookup("2gpu_intra_mpb")),
        "4gpu_intra_mpb": bench_group(lib, "4GPU Intra-MPB", [4, 5, 6, 7], make_lookup("4gpu_intra_mpb")),
        "8gpu_full_node": bench_group(lib, "8GPU Full Node (MPB+NODE)", list(range(8)), make_lookup("8gpu_full")),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
