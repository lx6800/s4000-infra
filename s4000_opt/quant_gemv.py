"""Native MTT S4000 (mp_22) W8A16 and W4A16 (group-128) Warp-Cooperative Decode GEMV."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_w4a16_w8a16_gemv.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_quant_gemv.so"
_LIB: ctypes.CDLL | None = None


def load_quant_gemv_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and not force_rebuild:
        return _LIB
    if force_rebuild or not _LIB_PATH.exists() or _LIB_PATH.stat().st_mtime < _SRC_PATH.stat().st_mtime:
        cmd = [
            "/usr/local/musa/bin/mcc",
            "--offload-arch=mp_22",
            "-O3",
            "-fno-fast-math",
            "-shared",
            "-fPIC",
            str(_SRC_PATH),
            "-o",
            str(_LIB_PATH),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.s4000_w8a16_gemv_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.s4000_w8a16_gemv_bf16.restype = ctypes.c_int

    lib.s4000_w4a16_g128_gemv_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.s4000_w4a16_g128_gemv_bf16.restype = ctypes.c_int
    _LIB = lib
    return lib


def quantize_w8_per_channel(weight_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight to symmetric INT8 + per-channel FP32 scale."""
    wf = weight_bf16.float()
    max_abs = wf.abs().amax(dim=1).clamp(min=1e-8)
    scales = (max_abs / 127.0).contiguous()
    w_q = torch.round(wf / scales.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
    return w_q, scales


def quantize_w4_g128(weight_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight to packed uint8 (2x INT4) + group-128 asymmetric FP32 scales/zeros."""
    N, K = weight_bf16.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    wf = weight_bf16.float().view(N, K // 128, 128)
    w_min = wf.amin(dim=2)
    w_max = wf.amax(dim=2)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-8).contiguous()
    zeros = (-w_min / scales).clamp(0.0, 15.0).contiguous()
    q = torch.round(wf / scales.unsqueeze(2) + zeros.unsqueeze(2)).clamp(0, 15).to(torch.uint8)
    q = q.view(N, K // 2, 2)
    packed = (q[:, :, 0] | (q[:, :, 1] << 4)).contiguous()
    return packed, scales, zeros


def w8a16_gemv(x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    M, K = x.shape
    N = w_q.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    lib = load_quant_gemv_lib()
    stream = torch.musa.current_stream(x.device).musa_stream
    rc = lib.s4000_w8a16_gemv_bf16(
        out.data_ptr(), x.data_ptr(), w_q.data_ptr(), scales.data_ptr(), M, N, K, stream
    )
    if rc != 0:
        raise RuntimeError(f"s4000_w8a16_gemv_bf16 failed with musaError={rc}")
    return out


def w4a16_g128_gemv(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    M, K = x.shape
    N = w_q.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    lib = load_quant_gemv_lib()
    stream = torch.musa.current_stream(x.device).musa_stream
    rc = lib.s4000_w4a16_g128_gemv_bf16(
        out.data_ptr(), x.data_ptr(), w_q.data_ptr(), scales.data_ptr(), zeros.data_ptr(), M, N, K, stream
    )
    if rc != 0:
        raise RuntimeError(f"s4000_w4a16_g128_gemv_bf16 failed with musaError={rc}")
    return out
