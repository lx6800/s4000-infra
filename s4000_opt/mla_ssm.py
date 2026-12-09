"""Native MTT S4000 (mp_22) DeepSeek-V3 Absorbed MLA Decode & Mamba-2 Selective SSM Scan."""
from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_mla_and_ssm.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_mla_ssm.so"
_LIB: ctypes.CDLL | None = None


def load_mla_ssm_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_mla_absorbed_decode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_mla_absorbed_decode.restype = ctypes.c_int

    lib.s4000_selective_ssm_scan.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.s4000_selective_ssm_scan.restype = ctypes.c_int
    _LIB = lib
    return lib


def mla_absorbed_decode(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    num_splits: int = 32,
    sm_scale: float | None = None,
    workspace: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    B, H, D_lat = q_nope.shape
    S = c_kv.shape[1]
    assert D_lat == 512 and q_rope.shape[-1] == 64
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(192.0)  # DeepSeek-V3 qk_head_dim = 128 + 64 = 192
    if workspace is None:
        out = torch.empty((B, H, 512), dtype=torch.bfloat16, device=q_nope.device)
        pO = torch.empty((B, H, num_splits, 512), dtype=torch.float32, device=q_nope.device)
        pM = torch.empty((B, H, num_splits), dtype=torch.float32, device=q_nope.device)
        pL = torch.empty((B, H, num_splits), dtype=torch.float32, device=q_nope.device)
    else:
        out, pO, pM, pL = workspace
    lib = load_mla_ssm_lib()
    stream = torch.musa.current_stream(q_nope.device).musa_stream
    rc = lib.s4000_mla_absorbed_decode(
        out.data_ptr(), pO.data_ptr(), pM.data_ptr(), pL.data_ptr(),
        q_nope.data_ptr(), q_rope.data_ptr(), c_kv.data_ptr(), k_rope.data_ptr(),
        B, H, S, num_splits, float(sm_scale), stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_mla_absorbed_decode failed: {rc}")
    return out


def selective_ssm_scan(
    u: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    D_skip: torch.Tensor,
    y_out: torch.Tensor | None = None,
    h_final: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, L, D = u.shape
    D_state = A.shape[1]
    if y_out is None:
        y_out = torch.empty_like(u)
    if h_final is None:
        h_final = torch.empty((B, D, D_state), dtype=torch.float32, device=u.device)
    lib = load_mla_ssm_lib()
    stream = torch.musa.current_stream(u.device).musa_stream
    rc = lib.s4000_selective_ssm_scan(
        y_out.data_ptr(), h_final.data_ptr(),
        u.data_ptr(), dt.data_ptr(), A.data_ptr(), B_in.data_ptr(), C_in.data_ptr(), D_skip.data_ptr(),
        B, L, D, D_state, stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_selective_ssm_scan failed: {rc}")
    return y_out, h_final
