"""Native MTT S4000 (mp_22) Zero-Materialization Fused Cross-Entropy & GRPO+KL Forward/Backward."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_fused_grpo_ce.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_grpo_ce.so"
_LIB: ctypes.CDLL | None = None


def load_grpo_ce_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_fused_ce_fwd_bwd_inplace.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_fused_ce_fwd_bwd_inplace.restype = ctypes.c_int

    lib.s4000_fused_grpo_fwd_bwd_inplace.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_fused_grpo_fwd_bwd_inplace.restype = ctypes.c_int
    _LIB = lib
    return lib


def fused_ce_fwd_bwd_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    compute_bwd: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, V = logits.shape
    loss = torch.empty((N,), dtype=torch.float32, device=logits.device)
    logp = torch.empty((N,), dtype=torch.float32, device=logits.device)
    lib = load_grpo_ce_lib()
    stream = torch.musa.current_stream(logits.device).musa_stream
    rc = lib.s4000_fused_ce_fwd_bwd_inplace(
        logits.data_ptr(), loss.data_ptr(), logp.data_ptr(), targets.data_ptr(),
        N, V, 1 if compute_bwd else 0, stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_fused_ce_fwd_bwd_inplace failed: {rc}")
    return loss, logp


def fused_grpo_fwd_bwd_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    beta_kl: float = 0.04,
    clip_eps: float = 0.2,
    compute_bwd: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, V = logits.shape
    loss = torch.empty((N,), dtype=torch.float32, device=logits.device)
    logp = torch.empty((N,), dtype=torch.float32, device=logits.device)
    lib = load_grpo_ce_lib()
    stream = torch.musa.current_stream(logits.device).musa_stream
    rc = lib.s4000_fused_grpo_fwd_bwd_inplace(
        logits.data_ptr(), loss.data_ptr(), logp.data_ptr(),
        targets.data_ptr(), old_logp.data_ptr(), ref_logp.data_ptr(), advantages.data_ptr(),
        N, V, float(beta_kl), float(clip_eps), 1 if compute_bwd else 0, stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_fused_grpo_fwd_bwd_inplace failed: {rc}")
    return loss, logp
