"""Native MTT S4000 (mp_22) Multi-LoRA Punica SGMV Serving Kernel."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_punica_sgmv.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_punica_sgmv.so"
_LIB: ctypes.CDLL | None = None


def load_punica_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_punica_sgmv_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_punica_sgmv_bf16.restype = ctypes.c_int
    _LIB = lib
    return lib


def punica_sgmv_bf16(
    y: torch.Tensor,
    x: torch.Tensor,
    a_all: torch.Tensor,
    b_all_rn: torch.Tensor,
    scales: torch.Tensor,
    adapter_ids: torch.Tensor,
    tmp_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    T, K = x.shape
    N = y.shape[1]
    R = a_all.shape[1]
    if tmp_scratch is None:
        tmp_scratch = torch.empty((T, R), dtype=torch.float32, device=x.device)
    lib = load_punica_lib()
    stream = torch.musa.current_stream(x.device).musa_stream
    rc = lib.s4000_punica_sgmv_bf16(
        y.data_ptr(), tmp_scratch.data_ptr(), x.data_ptr(),
        a_all.data_ptr(), b_all_rn.data_ptr(), scales.data_ptr(), adapter_ids.data_ptr(),
        T, K, N, R, stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_punica_sgmv_bf16 failed: {rc}")
    return y
