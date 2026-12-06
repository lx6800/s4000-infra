#!/usr/bin/env python3
"""Phase 4 Benchmark & Numerical Audit: Native mp_22 MUSA C++ Fused Kernels vs PyTorch Eager."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401


def build_library(src_mu: Path, out_so: Path) -> ctypes.CDLL:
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
    for fn_name in ("s4000_fused_add_rmsnorm_bf16", "s4000_fused_add_rmsnorm_fp16"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
    for fn_name in ("s4000_fused_silu_and_mul_bf16", "s4000_fused_silu_and_mul_fp16"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


def bench_us(fn, warmup: int = 15, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    vals = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0)
    vals.sort()
    return vals[len(vals) // 2]


def audit_and_bench_add_rmsnorm(lib: ctypes.CDLL, device: str = "musa:0") -> list[dict]:
    rows = []
    eps = 1e-6
    for dtype_name, dtype, fn_name in [
        ("bf16", torch.bfloat16, "s4000_fused_add_rmsnorm_bf16"),
        ("fp16", torch.float16, "s4000_fused_add_rmsnorm_fp16"),
    ]:
        c_fn = getattr(lib, fn_name)
        for hidden_size in (4096, 5120, 8192):
            for num_tokens in (1, 16, 128, 1024, 4096):
                torch.manual_seed(42)
                x = torch.randn((num_tokens, hidden_size), dtype=dtype, device=device)
                r_orig = torch.randn((num_tokens, hidden_size), dtype=dtype, device=device)
                w = torch.randn((hidden_size,), dtype=dtype, device=device) * 0.5 + 1.0

                # Reference eager PyTorch
                r_ref = r_orig.clone()
                r_ref.add_(x)
                r_f32 = r_ref.float()
                inv_rms = torch.rsqrt(r_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
                out_ref = (r_f32 * inv_rms * w.float()).to(dtype)

                # Fused mp_22 kernel
                r_fused = r_orig.clone()
                out_fused = torch.empty_like(x)
                stream_ptr = torch.musa.current_stream(device).musa_stream
                rc = c_fn(
                    out_fused.data_ptr(),
                    r_fused.data_ptr(),
                    x.data_ptr(),
                    w.data_ptr(),
                    num_tokens,
                    hidden_size,
                    eps,
                    stream_ptr,
                )
                assert rc == 0, f"Kernel launch failed rc={rc}"
                torch.musa.synchronize(device)

                max_abs_err_out = (out_fused.float() - out_ref.float()).abs().max().item()
                max_abs_err_res = (r_fused.float() - r_ref.float()).abs().max().item()
                exact_res_bytes = bool(torch.equal(r_fused.cpu().view(torch.uint16), r_ref.cpu().view(torch.uint16)))

                # Timing: Eager PyTorch (add + rmsnorm)
                r_tmp = r_orig.clone()
                def run_eager():
                    r_tmp.copy_(r_orig)
                    r_tmp.add_(x)
                    rf = r_tmp.float()
                    return (rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(dtype)

                # Exclude r_tmp.copy_ by benchmarking just add + rmsnorm on r_tmp in-place with small x
                x_zero = torch.zeros_like(x)
                def run_eager_pure():
                    r_tmp.add_(x_zero)
                    rf = r_tmp.float()
                    return (rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(dtype)

                def run_fused():
                    c_fn(
                        out_fused.data_ptr(),
                        r_fused.data_ptr(),
                        x_zero.data_ptr(),
                        w.data_ptr(),
                        num_tokens,
                        hidden_size,
                        eps,
                        stream_ptr,
                    )

                eager_us = bench_us(run_eager_pure, warmup=10, iters=60)
                fused_us = bench_us(run_fused, warmup=10, iters=60)
                # Minimum traffic for fused: read x, read r, write r, write out (+ weight) = 4 * num_tokens * hidden * 2 bytes
                bytes_moved = 4.0 * num_tokens * hidden_size * 2.0 + hidden_size * 2.0
                eff_bw = bytes_moved / (fused_us * 1e-6) / 1e9

                row = {
                    "op": "fused_add_rmsnorm",
                    "dtype": dtype_name,
                    "num_tokens": num_tokens,
                    "hidden_size": hidden_size,
                    "eager_us": round(eager_us, 2),
                    "fused_us": round(fused_us, 2),
                    "speedup": round(eager_us / max(fused_us, 1e-6), 2),
                    "effective_bw_gbs": round(eff_bw, 2),
                    "max_abs_err_out": round(max_abs_err_out, 6),
                    "max_abs_err_res": round(max_abs_err_res, 6),
                    "exact_residual_bitwise": exact_res_bytes,
                }
                rows.append(row)
                print(
                    f"  [Add+RMSNorm {dtype_name} T={num_tokens:4d} H={hidden_size}] "
                    f"eager={row['eager_us']:7.1f} us | fused={row['fused_us']:6.1f} us "
                    f"| {row['speedup']:5.2f}x | {row['effective_bw_gbs']:6.1f} GB/s "
                    f"| max_err={row['max_abs_err_out']:.2e} res_exact={exact_res_bytes}",
                    flush=True,
                )
    return rows


def audit_and_bench_silu_mul(lib: ctypes.CDLL, device: str = "musa:0") -> list[dict]:
    rows = []
    for dtype_name, dtype, fn_name in [
        ("bf16", torch.bfloat16, "s4000_fused_silu_and_mul_bf16"),
        ("fp16", torch.float16, "s4000_fused_silu_and_mul_fp16"),
    ]:
        c_fn = getattr(lib, fn_name)
        for d in (4096, 13824):
            for num_tokens in (1, 16, 128, 1024, 4096):
                torch.manual_seed(42)
                inp = torch.randn((num_tokens, 2 * d), dtype=dtype, device=device)
                gate, up = inp.chunk(2, dim=-1)
                out_ref = (F.silu(gate.float()) * up.float()).to(dtype)

                out_fused = torch.empty((num_tokens, d), dtype=dtype, device=device)
                stream_ptr = torch.musa.current_stream(device).musa_stream
                rc = c_fn(out_fused.data_ptr(), inp.data_ptr(), num_tokens, d, stream_ptr)
                assert rc == 0, f"Kernel launch failed rc={rc}"
                torch.musa.synchronize(device)

                max_abs_err = (out_fused.float() - out_ref.float()).abs().max().item()

                def run_eager():
                    g, u = inp.chunk(2, dim=-1)
                    return F.silu(g) * u

                def run_fused():
                    c_fn(out_fused.data_ptr(), inp.data_ptr(), num_tokens, d, stream_ptr)

                eager_us = bench_us(run_eager, warmup=10, iters=60)
                fused_us = bench_us(run_fused, warmup=10, iters=60)
                # Read 2*d + write d = 3 * num_tokens * d * 2 bytes
                bytes_moved = 3.0 * num_tokens * d * 2.0
                eff_bw = bytes_moved / (fused_us * 1e-6) / 1e9

                row = {
                    "op": "fused_silu_and_mul",
                    "dtype": dtype_name,
                    "num_tokens": num_tokens,
                    "intermediate_size": d,
                    "eager_us": round(eager_us, 2),
                    "fused_us": round(fused_us, 2),
                    "speedup": round(eager_us / max(fused_us, 1e-6), 2),
                    "effective_bw_gbs": round(eff_bw, 2),
                    "max_abs_err": round(max_abs_err, 6),
                }
                rows.append(row)
                print(
                    f"  [SiLU+Mul    {dtype_name} T={num_tokens:4d} D={d:5d}] "
                    f"eager={row['eager_us']:7.1f} us | fused={row['fused_us']:6.1f} us "
                    f"| {row['speedup']:5.2f}x | {row['effective_bw_gbs']:6.1f} GB/s "
                    f"| max_err={row['max_abs_err']:.2e}",
                    flush=True,
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="s4000_opt/csrc/s4000_fused_ops.mu")
    parser.add_argument("--lib", default="s4000_opt/csrc/lib_s4000_fused.so")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("-o", "--output", default="results/phase4_fused_kernels.json")
    args = parser.parse_args()

    lib = build_library(Path(args.src), Path(args.lib))
    print("\n=== Fused Add + RMSNorm (mp_22 native mcc -fno-fast-math) ===")
    rms_rows = audit_and_bench_add_rmsnorm(lib, args.device)
    print("\n=== Fused SiLU + Mul (mp_22 native mcc -fno-fast-math) ===")
    silu_rows = audit_and_bench_silu_mul(lib, args.device)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": args.device,
        "compiler_flags": "mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC",
        "fused_add_rmsnorm": rms_rows,
        "fused_silu_and_mul": silu_rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
