#!/usr/bin/env python3
"""Phase 6B Benchmark & Numerical Audit: Native mp_22 Fused 3D Vision RoPE (Fwd + Bwd) vs PyTorch Eager."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def build_lib(src_mu: Path, out_so: Path) -> ctypes.CDLL:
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
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out_so))
    for fn_name in ("s4000_vision_rope_3d_fwd_bf16", "s4000_vision_rope_3d_bwd_bf16"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
    return lib


def bench_us(fn, warmup: int = 10, iters: int = 60) -> float:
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


def eager_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half].float(), x[..., half:].float()
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase6b_vision_rope_3d.json")
    args = parser.parse_args()

    lib = build_lib(
        Path("s4000_opt/csrc/s4000_vision_rope_3d.mu"),
        Path("s4000_opt/csrc/lib_s4000_vision_rope_3d.so"),
    )
    device = "musa:0"
    stream_ptr = torch.musa.current_stream(device).musa_stream

    rows = []
    print("=== Phase 6B: Native mp_22 Fused 3D Vision RoPE (Fwd + Bwd, BF16) ===", flush=True)
    for num_tokens, num_heads, head_dim in [
        (1024, 16, 80),
        (4096, 16, 80),
        (4096, 16, 128),
        (16384, 16, 80),
        (16384, 32, 128),
    ]:
        torch.manual_seed(17)
        x = torch.randn((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        angles = torch.randn((num_tokens, head_dim // 2), dtype=torch.float32, device=device)
        cos = torch.cos(angles).contiguous()
        sin = torch.sin(angles).contiguous()
        dy = torch.randn_like(x)

        # Reference Fwd + Bwd
        y_ref = eager_rope(x, cos, sin)
        (dx_ref,) = torch.autograd.grad(y_ref.float(), (x,), dy.float())
        dx_ref = dx_ref.to(torch.bfloat16)

        # Fused Fwd + Bwd
        y_f = torch.empty_like(x)
        dx_f = torch.empty_like(x)
        assert lib.s4000_vision_rope_3d_fwd_bf16(y_f.data_ptr(), x.data_ptr(), cos.data_ptr(), sin.data_ptr(), num_tokens, num_heads, head_dim, stream_ptr) == 0
        assert lib.s4000_vision_rope_3d_bwd_bf16(dx_f.data_ptr(), dy.data_ptr(), cos.data_ptr(), sin.data_ptr(), num_tokens, num_heads, head_dim, stream_ptr) == 0
        torch.musa.synchronize(device)

        fwd_err = float((y_f.float() - y_ref.float()).abs().max().item())
        bwd_err = float((dx_f.float() - dx_ref.float()).abs().max().item())

        x_det = x.detach()
        eager_fwd_us = bench_us(lambda: eager_rope(x_det, cos, sin))
        fused_fwd_us = bench_us(
            lambda: lib.s4000_vision_rope_3d_fwd_bf16(y_f.data_ptr(), x_det.data_ptr(), cos.data_ptr(), sin.data_ptr(), num_tokens, num_heads, head_dim, stream_ptr)
        )

        def eager_bwd_only():
            half = head_dim // 2
            g0, g1 = dy[..., :half].float(), dy[..., half:].float()
            c, s = cos.unsqueeze(1), sin.unsqueeze(1)
            return torch.cat([g0 * c + g1 * s, g1 * c - g0 * s], dim=-1).to(torch.bfloat16)

        eager_bwd_us = bench_us(eager_bwd_only)
        fused_bwd_us = bench_us(
            lambda: lib.s4000_vision_rope_3d_bwd_bf16(dx_f.data_ptr(), dy.data_ptr(), cos.data_ptr(), sin.data_ptr(), num_tokens, num_heads, head_dim, stream_ptr)
        )

        row = {
            "num_tokens": num_tokens,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "eager_fwd_us": round(eager_fwd_us, 2),
            "fused_fwd_us": round(fused_fwd_us, 2),
            "fwd_speedup": round(eager_fwd_us / max(fused_fwd_us, 1e-6), 2),
            "eager_bwd_us": round(eager_bwd_us, 2),
            "fused_bwd_us": round(fused_bwd_us, 2),
            "bwd_speedup": round(eager_bwd_us / max(fused_bwd_us, 1e-6), 2),
            "max_fwd_err": round(fwd_err, 6),
            "max_bwd_err": round(bwd_err, 6),
        }
        rows.append(row)
        print(
            f"  [3D-RoPE N={num_tokens:5d} H={num_heads:2d} D={head_dim:3d}] "
            f"Fwd: {row['eager_fwd_us']:7.1f} -> {row['fused_fwd_us']:6.1f} us ({row['fwd_speedup']:4.2f}x, err={fwd_err:.1e}) | "
            f"Bwd: {row['eager_bwd_us']:7.1f} -> {row['fused_bwd_us']:6.1f} us ({row['bwd_speedup']:4.2f}x, err={bwd_err:.1e})",
            flush=True,
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler_flags": "mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC",
        "results": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
