"""Native MTT S4000 (mp_22) Fused Speculative / MTP Verification Kernels."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_spec_verify.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_spec_verify.so"
_LIB: ctypes.CDLL | None = None


def load_spec_verify_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_spec_greedy_verify.argtypes = [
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
    lib.s4000_spec_greedy_verify.restype = ctypes.c_int

    lib.s4000_spec_rejection_verify.argtypes = [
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
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_spec_rejection_verify.restype = ctypes.c_int
    _LIB = lib
    return lib


def spec_greedy_verify(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    workspace: Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, Kp1, V = target_logits.shape
    K = Kp1 - 1
    if workspace is None:
        accepted = torch.empty((B, Kp1), dtype=torch.int32, device=target_logits.device)
        num_acc = torch.empty((B,), dtype=torch.int32, device=target_logits.device)
        pred_scratch = torch.empty((B, Kp1), dtype=torch.int32, device=target_logits.device)
    else:
        accepted, num_acc, pred_scratch = workspace
    lib = load_spec_verify_lib()
    stream = torch.musa.current_stream(target_logits.device).musa_stream
    rc = lib.s4000_spec_greedy_verify(
        accepted.data_ptr(),
        num_acc.data_ptr(),
        pred_scratch.data_ptr(),
        target_logits.data_ptr(),
        draft_ids.data_ptr(),
        B,
        K,
        V,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_spec_greedy_verify failed: {rc}")
    return accepted, num_acc


def spec_rejection_verify(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    uniform_rand: torch.Tensor,
    temperature: float = 0.8,
    workspace: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, Kp1, V = target_logits.shape
    K = Kp1 - 1
    if workspace is None:
        accepted = torch.empty((B, Kp1), dtype=torch.int32, device=target_logits.device)
        num_acc = torch.empty((B,), dtype=torch.int32, device=target_logits.device)
        pt_scratch = torch.empty((B, K), dtype=torch.float32, device=target_logits.device)
        fb_scratch = torch.empty((B, Kp1), dtype=torch.int32, device=target_logits.device)
    else:
        accepted, num_acc, pt_scratch, fb_scratch = workspace
    lib = load_spec_verify_lib()
    stream = torch.musa.current_stream(target_logits.device).musa_stream
    rc = lib.s4000_spec_rejection_verify(
        accepted.data_ptr(),
        num_acc.data_ptr(),
        pt_scratch.data_ptr(),
        fb_scratch.data_ptr(),
        target_logits.data_ptr(),
        draft_ids.data_ptr(),
        draft_probs.data_ptr(),
        uniform_rand.data_ptr(),
        B,
        K,
        V,
        float(temperature),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_spec_rejection_verify failed: {rc}")
    return accepted, num_acc
