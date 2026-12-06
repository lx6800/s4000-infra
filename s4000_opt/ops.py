"""Python wrapper for native MTT S4000 (mp_22) fused MUSA C++ kernels."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    csrc = Path(__file__).resolve().parent / "csrc"
    src_mu = csrc / "s4000_fused_ops.mu"
    out_so = csrc / "lib_s4000_fused.so"
    if not out_so.exists() or out_so.stat().st_mtime < src_mu.stat().st_mtime:
        musa_home = os.environ.get("MUSA_HOME", "/usr/local/musa")
        mcc = os.path.join(musa_home, "bin", "mcc")
        subprocess.run(
            [mcc, "--offload-arch=mp_22", "-O3", "-fno-fast-math", "-shared", "-fPIC", str(src_mu), "-o", str(out_so)],
            check=True,
        )
    lib = ctypes.CDLL(str(out_so))
    for name in ("s4000_fused_add_rmsnorm_bf16", "s4000_fused_add_rmsnorm_fp16"):
        fn = getattr(lib, name)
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
    for name in ("s4000_fused_silu_and_mul_bf16", "s4000_fused_silu_and_mul_fp16"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    _LIB = lib
    return lib


def fused_add_rmsnorm(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place residual += hidden, then RMSNorm(residual, weight) in a single mp_22 kernel."""
    assert hidden.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
    assert hidden.shape == residual.shape
    hidden_size = hidden.shape[-1]
    assert hidden_size % 8 == 0, f"hidden_size must be divisible by 8, got {hidden_size}"
    num_tokens = hidden.numel() // hidden_size
    if out is None:
        out = torch.empty_like(hidden)

    lib = _get_lib()
    dev = hidden.device
    with torch.musa.device(dev):
        stream_ptr = torch.musa.current_stream(dev).musa_stream
        if hidden.dtype == torch.bfloat16:
            rc = lib.s4000_fused_add_rmsnorm_bf16(
                out.data_ptr(), residual.data_ptr(), hidden.data_ptr(), weight.data_ptr(),
                num_tokens, hidden_size, eps, stream_ptr,
            )
        elif hidden.dtype == torch.float16:
            rc = lib.s4000_fused_add_rmsnorm_fp16(
                out.data_ptr(), residual.data_ptr(), hidden.data_ptr(), weight.data_ptr(),
                num_tokens, hidden_size, eps, stream_ptr,
            )
        else:
            raise TypeError(f"Unsupported dtype {hidden.dtype}; expected bfloat16 or float16")
    if rc != 0:
        raise RuntimeError(f"s4000_fused_add_rmsnorm failed with musaError={rc}")
    return out, residual


def fused_silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Fused SwiGLU SiLU(gate) * up on mp_22 for x of shape [..., 2 * d]."""
    assert x.is_contiguous()
    d2 = x.shape[-1]
    assert d2 % 16 == 0, f"last dim must be divisible by 16, got {d2}"
    d = d2 // 2
    num_tokens = x.numel() // d2
    if out is None:
        out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)

    lib = _get_lib()
    dev = x.device
    with torch.musa.device(dev):
        stream_ptr = torch.musa.current_stream(dev).musa_stream
        if x.dtype == torch.bfloat16:
            rc = lib.s4000_fused_silu_and_mul_bf16(out.data_ptr(), x.data_ptr(), num_tokens, d, stream_ptr)
        elif x.dtype == torch.float16:
            rc = lib.s4000_fused_silu_and_mul_fp16(out.data_ptr(), x.data_ptr(), num_tokens, d, stream_ptr)
        else:
            raise TypeError(f"Unsupported dtype {x.dtype}; expected bfloat16 or float16")
    if rc != 0:
        raise RuntimeError(f"s4000_fused_silu_and_mul failed with musaError={rc}")
    return out
