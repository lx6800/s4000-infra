#!/usr/bin/env python3
"""Phase 5 Benchmark & Multi-GPU Duplex Byte-Exact Audit: musa_kvcacheio on MTT S4000 (mp_22)."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import threading
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def build_kv_lib(src_mu: Path, out_so: Path) -> ctypes.CDLL:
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
    for fn_name in ("s4000_kv_offload_d2h", "s4000_kv_reload_h2d"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
    return lib


def audit_multi_gpu_duplex(lib: ctypes.CDLL, gpu_ids: list[int], rounds: int = 8) -> dict:
    """Concurrent multi-GPU full-duplex D2H + H2D stress test verifying 0 differing bytes."""
    page_bytes = 64 * 1024  # 64 KiB pages
    num_pages = 256  # 16 MiB per direction per GPU
    page_elems = page_bytes // 4  # int32 for exact deterministic patterns
    total_checks = 0
    total_byte_diffs = 0
    errors: list[str] = []
    lock = threading.Lock()

    def worker(dev_id: int) -> None:
        nonlocal total_checks, total_byte_diffs
        torch.musa.set_device(dev_id)
        dev = f"musa:{dev_id}"
        s_d2h = torch.musa.Stream(device=dev)
        s_h2d = torch.musa.Stream(device=dev)

        pool_src = torch.empty((num_pages * 2, page_elems), dtype=torch.int32, device=dev)
        pool_dst = torch.zeros((num_pages * 2, page_elems), dtype=torch.int32, device=dev)
        stg_d2h = torch.empty((num_pages, page_elems), dtype=torch.int32, device=dev)
        stg_h2d = torch.empty((num_pages, page_elems), dtype=torch.int32, device=dev)
        h_d2h = torch.empty((num_pages, page_elems), dtype=torch.int32, pin_memory=True)
        h_h2d = torch.empty((num_pages, page_elems), dtype=torch.int32, pin_memory=True)

        # Scrambled non-contiguous indices
        perm = torch.randperm(num_pages * 2, device=dev)[:num_pages].to(torch.int64)
        perm_dst = torch.randperm(num_pages * 2, device=dev)[:num_pages].to(torch.int64)

        for r in range(rounds):
            # Unique per-(dev, round) deterministic pattern
            tag_a = (dev_id + 1) * 100000 + r * 1000
            tag_b = (dev_id + 1) * 200000 + r * 1000
            ref_a = (torch.arange(num_pages, dtype=torch.int32).unsqueeze(1) + tag_a).expand(num_pages, page_elems).contiguous()
            ref_b = (torch.arange(num_pages, dtype=torch.int32).unsqueeze(1) + tag_b).expand(num_pages, page_elems).contiguous()

            # Write ref_a into scattered pool_src pages; ref_b into pinned h_h2d
            pool_src[perm] = ref_a.to(dev)
            h_h2d.copy_(ref_b)
            torch.musa.synchronize(dev_id)

            # Launch D2H and H2D concurrently on separate streams!
            rc1 = lib.s4000_kv_offload_d2h(
                dev_id,
                h_d2h.data_ptr(),
                stg_d2h.data_ptr(),
                pool_src.data_ptr(),
                perm.data_ptr(),
                num_pages,
                page_bytes,
                s_d2h.musa_stream,
            )
            rc2 = lib.s4000_kv_reload_h2d(
                dev_id,
                pool_dst.data_ptr(),
                stg_h2d.data_ptr(),
                h_h2d.data_ptr(),
                perm_dst.data_ptr(),
                num_pages,
                page_bytes,
                s_h2d.musa_stream,
            )
            s_d2h.synchronize()
            s_h2d.synchronize()

            if rc1 != 0 or rc2 != 0:
                with lock:
                    errors.append(f"GPU {dev_id} round {r}: rc_d2h={rc1} rc_h2d={rc2}")
                continue

            # Byte-exact check on both directions
            diffs_a = int((h_d2h != ref_a).sum().item()) * 4
            got_b = pool_dst[perm_dst].cpu()
            diffs_b = int((got_b != ref_b).sum().item()) * 4
            with lock:
                total_checks += 2
                total_byte_diffs += diffs_a + diffs_b
                if diffs_a or diffs_b:
                    errors.append(f"GPU {dev_id} round {r}: diffs_d2h={diffs_a}B diffs_h2d={diffs_b}B")

        del pool_src, pool_dst, stg_d2h, stg_h2d, h_d2h, h_h2d
        torch.musa.empty_cache()

    threads = [threading.Thread(target=worker, args=(gid,)) for gid in gpu_ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    res = {
        "gpu_ids": gpu_ids,
        "rounds_per_gpu": rounds,
        "total_duplex_transfers": total_checks,
        "total_byte_diffs": total_byte_diffs,
        "errors": errors,
        "passed": len(errors) == 0 and total_byte_diffs == 0,
    }
    print(
        f"  [Multi-GPU Duplex Audit {gpu_ids}] transfers={total_checks} | byte_diffs={total_byte_diffs} | passed={res['passed']}",
        flush=True,
    )
    return res


def bench_kv_offload(lib: ctypes.CDLL, device_id: int = 0) -> list[dict]:
    """Compare stock per-page offload vs musa_kvcacheio uint4 gather/scatter + contiguous DMA across 48-layer KV sizes."""
    torch.musa.set_device(device_id)
    dev = f"musa:{device_id}"
    stream = torch.musa.Stream(device=dev)

    total_bytes = 32 * 1024 * 1024  # 32 MiB per batch
    rows = []
    for page_kb in (16, 32, 64, 128, 256, 512):
        page_bytes = page_kb * 1024
        num_pages = total_bytes // page_bytes
        page_elems = page_bytes // 2  # bf16

        pool = torch.empty((num_pages * 2, page_elems), dtype=torch.bfloat16, device=dev)
        stg = torch.empty((num_pages, page_elems), dtype=torch.bfloat16, device=dev)
        idx = torch.arange(0, num_pages * 2, 2, dtype=torch.int64, device=dev)
        h_contig = torch.empty((num_pages, page_elems), dtype=torch.bfloat16, pin_memory=True)
        h_pages = [torch.empty(page_elems, dtype=torch.bfloat16, pin_memory=True) for _ in range(num_pages)]

        iters = 8

        # Stock per-page D2H
        for p in range(min(8, num_pages)):
            h_pages[p].copy_(pool[p * 2], non_blocking=True)
        torch.musa.synchronize(device_id)
        t0 = time.perf_counter()
        for _ in range(iters):
            for p in range(num_pages):
                h_pages[p].copy_(pool[p * 2], non_blocking=True)
            torch.musa.synchronize(device_id)
        stock_d2h_s = (time.perf_counter() - t0) / iters

        # Stock per-page H2D
        t0 = time.perf_counter()
        for _ in range(iters):
            for p in range(num_pages):
                pool[p * 2].copy_(h_pages[p], non_blocking=True)
            torch.musa.synchronize(device_id)
        stock_h2d_s = (time.perf_counter() - t0) / iters

        # musa_kvcacheio D2H
        for _ in range(3):
            lib.s4000_kv_offload_d2h(device_id, h_contig.data_ptr(), stg.data_ptr(), pool.data_ptr(), idx.data_ptr(), num_pages, page_bytes, stream.musa_stream)
        stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            lib.s4000_kv_offload_d2h(device_id, h_contig.data_ptr(), stg.data_ptr(), pool.data_ptr(), idx.data_ptr(), num_pages, page_bytes, stream.musa_stream)
            stream.synchronize()
        kvio_d2h_s = (time.perf_counter() - t0) / iters

        # musa_kvcacheio H2D
        for _ in range(3):
            lib.s4000_kv_reload_h2d(device_id, pool.data_ptr(), stg.data_ptr(), h_contig.data_ptr(), idx.data_ptr(), num_pages, page_bytes, stream.musa_stream)
        stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            lib.s4000_kv_reload_h2d(device_id, pool.data_ptr(), stg.data_ptr(), h_contig.data_ptr(), idx.data_ptr(), num_pages, page_bytes, stream.musa_stream)
            stream.synchronize()
        kvio_h2d_s = (time.perf_counter() - t0) / iters

        row = {
            "page_kb": page_kb,
            "num_pages": num_pages,
            "total_mb": 32,
            "stock_d2h_gbs": round(total_bytes / stock_d2h_s / 1e9, 2),
            "kvio_d2h_gbs": round(total_bytes / kvio_d2h_s / 1e9, 2),
            "d2h_speedup": round(stock_d2h_s / kvio_d2h_s, 2),
            "stock_h2d_gbs": round(total_bytes / stock_h2d_s / 1e9, 2),
            "kvio_h2d_gbs": round(total_bytes / kvio_h2d_s / 1e9, 2),
            "h2d_speedup": round(stock_h2d_s / kvio_h2d_s, 2),
        }
        rows.append(row)
        print(
            f"  page={page_kb:3d} KB ({num_pages:4d}p) | D2H: {row['stock_d2h_gbs']:5.2f} -> {row['kvio_d2h_gbs']:5.2f} GB/s ({row['d2h_speedup']:5.2f}x) "
            f"| H2D: {row['stock_h2d_gbs']:5.2f} -> {row['kvio_h2d_gbs']:5.2f} GB/s ({row['h2d_speedup']:5.2f}x)",
            flush=True,
        )
        del pool, stg, idx, h_contig, h_pages
        torch.musa.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="s4000_opt/csrc/kvcacheio_kernels.mu")
    parser.add_argument("--lib", default="s4000_opt/csrc/lib_s4000_kvcacheio.so")
    parser.add_argument("-o", "--output", default="results/phase5_kvcacheio.json")
    args = parser.parse_args()

    lib = build_kv_lib(Path(args.src), Path(args.lib))
    print("\n=== 1. Multi-GPU Full-Duplex Zero-Corruption Audit (GPUs 0,4,5,6,7) ===")
    duplex = audit_multi_gpu_duplex(lib, [0, 4, 5, 6, 7], rounds=10)

    print("\n=== 2. PCIe Gen5 KV Offload Benchmark (musa_kvcacheio vs Stock Per-Page) ===")
    bench_rows = bench_kv_offload(lib, device_id=0)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler_flags": "mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC",
        "multi_gpu_duplex_audit": duplex,
        "kv_offload_bench": bench_rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
