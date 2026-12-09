"""Native MTT S4000 (mp_22) INT8 Video-DiT Engine (Wan2.2 / Flux style)."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_dit_int8.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_dit_int8.so"
_LIB: ctypes.CDLL | None = None


def load_dit_int8_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_fused_adaln_modulate_int8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_fused_adaln_modulate_int8.restype = ctypes.c_int

    lib.s4000_fused_gate_res_adaln_int8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_fused_gate_res_adaln_int8.restype = ctypes.c_int

    lib.s4000_dit_rope_3d_qk.argtypes = [
        ctypes.c_void_p,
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
    lib.s4000_dit_rope_3d_qk.restype = ctypes.c_int
    _LIB = lib
    return lib


def fused_adaln_modulate_int8(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
    out_i8: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
    out_bf16: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T, H = x.shape
    if out_i8 is None:
        out_i8 = torch.empty((T, H), dtype=torch.int8, device=x.device)
    if out_scales is None:
        out_scales = torch.empty((T,), dtype=torch.float32, device=x.device)
    lib = load_dit_int8_lib()
    stream = torch.musa.current_stream(x.device).musa_stream
    rc = lib.s4000_fused_adaln_modulate_int8(
        out_i8.data_ptr(),
        out_scales.data_ptr(),
        out_bf16.data_ptr() if out_bf16 is not None else 0,
        x.data_ptr(),
        shift.data_ptr(),
        scale.data_ptr(),
        T,
        H,
        float(eps),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_fused_adaln_modulate_int8 failed: {rc}")
    return out_i8, out_scales


def fused_gate_res_adaln_int8(
    residual: torch.Tensor,
    proj: torch.Tensor,
    gate: torch.Tensor,
    shift2: torch.Tensor,
    scale2: torch.Tensor,
    eps: float = 1e-6,
    out_i8: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
    out_bf16: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T, H = residual.shape
    if out_i8 is None:
        out_i8 = torch.empty((T, H), dtype=torch.int8, device=residual.device)
    if out_scales is None:
        out_scales = torch.empty((T,), dtype=torch.float32, device=residual.device)
    lib = load_dit_int8_lib()
    stream = torch.musa.current_stream(residual.device).musa_stream
    rc = lib.s4000_fused_gate_res_adaln_int8(
        residual.data_ptr(),
        out_i8.data_ptr(),
        out_scales.data_ptr(),
        out_bf16.data_ptr() if out_bf16 is not None else 0,
        proj.data_ptr(),
        gate.data_ptr(),
        shift2.data_ptr(),
        scale2.data_ptr(),
        T,
        H,
        float(eps),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_fused_gate_res_adaln_int8 failed: {rc}")
    return out_i8, out_scales


def dit_rope_3d_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T, num_heads, head_dim = q.shape
    if q_out is None:
        q_out = torch.empty_like(q)
    if k_out is None:
        k_out = torch.empty_like(k)
    lib = load_dit_int8_lib()
    stream = torch.musa.current_stream(q.device).musa_stream
    rc = lib.s4000_dit_rope_3d_qk(
        q_out.data_ptr(),
        k_out.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        cos_tab.data_ptr(),
        sin_tab.data_ptr(),
        T,
        num_heads,
        head_dim,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_dit_rope_3d_qk failed: {rc}")
    return q_out, k_out
