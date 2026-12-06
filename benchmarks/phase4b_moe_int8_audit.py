#!/usr/bin/env python3
"""Phase 4B + Phase 6 Train Ops Audit: Add+RMSNorm+INT8 Quant, Mask-Safe TopK-Softmax, & Fused SwiGLU Backward on mp_22."""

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
    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out_so))
    lib.s4000_fused_add_rmsnorm_int8_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.s4000_fused_add_rmsnorm_int8_bf16.restype = ctypes.c_int

    lib.s4000_fused_topk_softmax_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_fused_topk_softmax_f32.restype = ctypes.c_int

    lib.s4000_fused_swiglu_bwd_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.s4000_fused_swiglu_bwd_bf16.restype = ctypes.c_int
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


def audit_add_rmsnorm_int8(lib: ctypes.CDLL, device: str = "musa:0") -> list[dict]:
    rows = []
    eps = 1e-6
    stream_ptr = torch.musa.current_stream(device).musa_stream
    for hidden in (4096, 5120, 8192):
        for tokens in (1, 16, 128, 1024, 4096):
            torch.manual_seed(7)
            x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
            r0 = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
            w = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0

            # Eager reference
            r_ref = r0.clone()
            r_ref.add_(x)
            rf = r_ref.float()
            y = rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
            scales_ref = (y.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
            q_ref = torch.round(y / scales_ref.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)

            # Fused mp_22 kernel
            r_f = r0.clone()
            q_f = torch.empty((tokens, hidden), dtype=torch.int8, device=device)
            s_f = torch.empty((tokens,), dtype=torch.float32, device=device)
            rc = lib.s4000_fused_add_rmsnorm_int8_bf16(
                q_f.data_ptr(), s_f.data_ptr(), r_f.data_ptr(), x.data_ptr(), w.data_ptr(),
                tokens, hidden, eps, stream_ptr,
            )
            assert rc == 0
            torch.musa.synchronize(device)

            max_q_diff = int((q_f.int() - q_ref.int()).abs().max().item())
            max_scale_rel = float(((s_f - scales_ref).abs() / scales_ref.clamp(min=1e-9)).max().item())

            x_zero = torch.zeros_like(x)
            r_tmp = r0.clone()
            def run_eager():
                r_tmp.add_(x_zero)
                rf_ = r_tmp.float()
                y_ = rf_ * torch.rsqrt(rf_.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
                sc = (y_.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
                return torch.round(y_ / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8), sc

            def run_fused():
                lib.s4000_fused_add_rmsnorm_int8_bf16(
                    q_f.data_ptr(), s_f.data_ptr(), r_f.data_ptr(), x_zero.data_ptr(), w.data_ptr(),
                    tokens, hidden, eps, stream_ptr,
                )

            eager_us = bench_us(run_eager)
            fused_us = bench_us(run_fused)
            row = {
                "tokens": tokens,
                "hidden": hidden,
                "eager_us": round(eager_us, 2),
                "fused_us": round(fused_us, 2),
                "speedup": round(eager_us / max(fused_us, 1e-6), 2),
                "max_int8_code_diff": max_q_diff,
                "max_scale_rel_err": round(max_scale_rel, 7),
            }
            rows.append(row)
            print(
                f"  [Add+RMSNorm+INT8 T={tokens:4d} H={hidden}] eager={row['eager_us']:7.1f} us | fused={row['fused_us']:6.1f} us "
                f"| {row['speedup']:5.2f}x | max_q_diff={max_q_diff} | scale_rel={max_scale_rel:.2e}",
                flush=True,
            )
    return rows


def audit_topk_softmax(lib: ctypes.CDLL, device: str = "musa:0") -> list[dict]:
    rows = []
    stream_ptr = torch.musa.current_stream(device).musa_stream

    # 1. Edge-case NaN / -inf duplicate-ID safety test
    bad_logits = torch.full((64, 128), float("-inf"), dtype=torch.float32, device=device)
    bad_logits[:32, :4] = torch.randn((32, 4), device=device)
    bad_logits[32:, 0] = float("nan")
    tw = torch.empty((64, 8), dtype=torch.float32, device=device)
    ti = torch.empty((64, 8), dtype=torch.int32, device=device)
    rc = lib.s4000_fused_topk_softmax_f32(tw.data_ptr(), ti.data_ptr(), bad_logits.data_ptr(), 64, 128, 8, 1, stream_ptr)
    assert rc == 0
    torch.musa.synchronize(device)
    ti_cpu = ti.cpu().tolist()
    dups = sum(1 for row in ti_cpu if len(set(row)) != len(row))
    nan_weights = bool(torch.isnan(tw).any().item())
    print(f"  [TopK-Softmax -inf/NaN Safety] duplicate_id_rows={dups}/64 | nan_weights={nan_weights}", flush=True)

    for num_experts, topk in [(64, 6), (128, 8)]:
        for tokens in (1, 16, 128, 1024, 4096):
            torch.manual_seed(99)
            logits = torch.randn((tokens, num_experts), dtype=torch.float32, device=device)
            probs = torch.softmax(logits, dim=-1)
            ref_w, ref_i = torch.topk(probs, k=topk, dim=-1)
            ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)

            out_w = torch.empty((tokens, topk), dtype=torch.float32, device=device)
            out_i = torch.empty((tokens, topk), dtype=torch.int32, device=device)
            rc = lib.s4000_fused_topk_softmax_f32(
                out_w.data_ptr(), out_i.data_ptr(), logits.data_ptr(), tokens, num_experts, topk, 1, stream_ptr
            )
            assert rc == 0
            torch.musa.synchronize(device)

            id_exact = bool(torch.equal(out_i.cpu().long(), ref_i.cpu()))
            max_w_err = float((out_w.cpu() - ref_w.cpu()).abs().max().item())

            def run_eager():
                p = torch.softmax(logits, dim=-1)
                w_, i_ = torch.topk(p, k=topk, dim=-1)
                return w_ / w_.sum(dim=-1, keepdim=True), i_

            def run_fused():
                lib.s4000_fused_topk_softmax_f32(
                    out_w.data_ptr(), out_i.data_ptr(), logits.data_ptr(), tokens, num_experts, topk, 1, stream_ptr
                )

            eager_us = bench_us(run_eager)
            fused_us = bench_us(run_fused)
            row = {
                "tokens": tokens,
                "num_experts": num_experts,
                "topk": topk,
                "eager_us": round(eager_us, 2),
                "fused_us": round(fused_us, 2),
                "speedup": round(eager_us / max(fused_us, 1e-6), 2),
                "id_exact_match": id_exact,
                "max_weight_err": round(max_w_err, 7),
                "edge_case_duplicate_rows": dups,
            }
            rows.append(row)
            print(
                f"  [TopK-Softmax E={num_experts:3d} K={topk} T={tokens:4d}] eager={row['eager_us']:7.1f} us | fused={row['fused_us']:6.1f} us "
                f"| {row['speedup']:5.2f}x | id_exact={id_exact} | w_err={max_w_err:.2e}",
                flush=True,
            )
    return rows


def audit_swiglu_bwd(lib: ctypes.CDLL, device: str = "musa:0") -> list[dict]:
    rows = []
    stream_ptr = torch.musa.current_stream(device).musa_stream
    for tokens, d in [(512, 4096), (2048, 4096), (2048, 13824), (4096, 13824)]:
        torch.manual_seed(11)
        gate = torch.randn((tokens, d), dtype=torch.bfloat16, device=device, requires_grad=True)
        up = torch.randn((tokens, d), dtype=torch.bfloat16, device=device, requires_grad=True)
        dy = torch.randn((tokens, d), dtype=torch.bfloat16, device=device)

        # Autograd reference
        y = F.silu(gate.float()) * up.float()
        dg_ref, du_ref = torch.autograd.grad(y, (gate, up), dy.float())
        dg_ref = dg_ref.to(torch.bfloat16)
        du_ref = du_ref.to(torch.bfloat16)

        dg_f = torch.empty_like(gate)
        du_f = torch.empty_like(up)
        numel = tokens * d
        rc = lib.s4000_fused_swiglu_bwd_bf16(
            dg_f.data_ptr(), du_f.data_ptr(), dy.data_ptr(), gate.data_ptr(), up.data_ptr(), numel, stream_ptr
        )
        assert rc == 0
        torch.musa.synchronize(device)

        max_dg_err = float((dg_f.float() - dg_ref.float()).abs().max().item())
        max_du_err = float((du_f.float() - du_ref.float()).abs().max().item())

        g_det = gate.detach()
        u_det = up.detach()
        def run_eager():
            sig = torch.sigmoid(g_det)
            silu_g = g_det * sig
            du = dy * silu_g
            dg = dy * u_det * sig * (1.0 + g_det * (1.0 - sig))
            return dg, du

        def run_fused():
            lib.s4000_fused_swiglu_bwd_bf16(
                dg_f.data_ptr(), du_f.data_ptr(), dy.data_ptr(), g_det.data_ptr(), u_det.data_ptr(), numel, stream_ptr
            )

        eager_us = bench_us(run_eager)
        fused_us = bench_us(run_fused)
        row = {
            "tokens": tokens,
            "dim": d,
            "eager_us": round(eager_us, 2),
            "fused_us": round(fused_us, 2),
            "speedup": round(eager_us / max(fused_us, 1e-6), 2),
            "max_dgate_err": round(max_dg_err, 5),
            "max_dup_err": round(max_du_err, 5),
        }
        rows.append(row)
        print(
            f"  [SwiGLU-Bwd T={tokens:4d} D={d:5d}] eager={row['eager_us']:7.1f} us | fused={row['fused_us']:6.1f} us "
            f"| {row['speedup']:5.2f}x | dg_err={max_dg_err:.2e} du_err={max_du_err:.2e}",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="s4000_opt/csrc/s4000_moe_int8_ops.mu")
    parser.add_argument("--lib", default="s4000_opt/csrc/lib_s4000_moe_int8.so")
    parser.add_argument("-o", "--output", default="results/phase4b_moe_int8_train.json")
    args = parser.parse_args()

    lib = build_lib(Path(args.src), Path(args.lib))
    print("\n=== 1. Fused Add + RMSNorm + Dynamic Per-Token INT8 Quant (mp_22) ===")
    r_int8 = audit_add_rmsnorm_int8(lib)
    print("\n=== 2. Mask-Safe Ballot/Warp-Argmax TopK-Softmax (mp_22) ===")
    r_topk = audit_topk_softmax(lib)
    print("\n=== 3. Training Op: Fused SwiGLU Backward BF16 (mp_22) ===")
    r_bwd = audit_swiglu_bwd(lib)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler_flags": "mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC",
        "fused_add_rmsnorm_int8": r_int8,
        "fused_topk_softmax": r_topk,
        "fused_swiglu_bwd": r_bwd,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
