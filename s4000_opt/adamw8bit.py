"""Native MTT S4000 (mp_22) Fused FP32 AdamW, 8-bit Blockwise-256 AdamW, and BF16 Stochastic-Rounding AdamW."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_adamw8bit.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_adamw8bit.so"
_LIB: ctypes.CDLL | None = None


def load_adamw8bit_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_fused_adamw_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_fused_adamw_fp32.restype = ctypes.c_int

    lib.s4000_fused_adamw_8bit_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_fused_adamw_8bit_fp32.restype = ctypes.c_int

    lib.s4000_fused_adamw_8bit_bf16_sr.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.s4000_fused_adamw_8bit_bf16_sr.restype = ctypes.c_int
    _LIB = lib
    return lib


def allocate_adamw8bit_state(param: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = param.numel()
    n_blk = (n + 255) // 256
    dev = param.device
    m_q = torch.zeros((n,), dtype=torch.int8, device=dev)
    v_q = torch.zeros((n,), dtype=torch.uint8, device=dev)
    m_sc = torch.zeros((n_blk,), dtype=torch.float32, device=dev)
    v_sc = torch.zeros((n_blk,), dtype=torch.float32, device=dev)
    return m_q, v_q, m_sc, v_sc


def fused_adamw_fp32_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> None:
    lib = load_adamw8bit_lib()
    stream = torch.musa.current_stream(param.device).musa_stream
    rc = lib.s4000_fused_adamw_fp32(
        param.data_ptr(), grad.data_ptr(), m.data_ptr(), v.data_ptr(),
        param.numel(), step, lr, beta1, beta2, eps, weight_decay, stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_fused_adamw_fp32 failed: {rc}")


def fused_adamw_8bit_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    step: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    seed: int = 12345,
) -> None:
    m_q, v_q, m_sc, v_sc = state
    lib = load_adamw8bit_lib()
    stream = torch.musa.current_stream(param.device).musa_stream
    if param.dtype == torch.float32:
        rc = lib.s4000_fused_adamw_8bit_fp32(
            param.data_ptr(), grad.data_ptr(),
            m_q.data_ptr(), v_q.data_ptr(), m_sc.data_ptr(), v_sc.data_ptr(),
            param.numel(), step, lr, beta1, beta2, eps, weight_decay, stream,
        )
    elif param.dtype == torch.bfloat16:
        rc = lib.s4000_fused_adamw_8bit_bf16_sr(
            param.data_ptr(), grad.data_ptr(),
            m_q.data_ptr(), v_q.data_ptr(), m_sc.data_ptr(), v_sc.data_ptr(),
            param.numel(), step, lr, beta1, beta2, eps, weight_decay,
            (seed + step * 2654435761) & 0xFFFFFFFF, stream,
        )
    else:
        raise ValueError(f"Unsupported dtype: {param.dtype}")
    if rc != 0:
        raise RuntimeError(f"s4000_fused_adamw_8bit failed: {rc}")
