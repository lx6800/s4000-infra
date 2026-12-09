"""Native MTT S4000 (mp_22) Scientific Computing / HPC Suite (3D PDE Stencil & Tiled N-Body)."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_hpc_suite.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_hpc_suite.so"
_LIB: ctypes.CDLL | None = None


def load_hpc_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_stencil_3d_7pt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.s4000_stencil_3d_7pt.restype = ctypes.c_int

    lib.s4000_nbody_tiled_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.s4000_nbody_tiled_fp32.restype = ctypes.c_int
    _LIB = lib
    return lib


def stencil_3d_7pt(
    grid_in: torch.Tensor,
    grid_out: torch.Tensor | None = None,
    c0: float = 0.4,
    c1: float = 0.1,
) -> torch.Tensor:
    nz, ny, nx = grid_in.shape
    if grid_out is None:
        grid_out = torch.zeros_like(grid_in)
    lib = load_hpc_lib()
    stream = torch.musa.current_stream(grid_in.device).musa_stream
    rc = lib.s4000_stencil_3d_7pt(
        grid_out.data_ptr(), grid_in.data_ptr(), nx, ny, nz, float(c0), float(c1), stream
    )
    if rc != 0:
        raise RuntimeError(f"s4000_stencil_3d_7pt failed: {rc}")
    return grid_out


def nbody_tiled_fp32(
    pos_mass: torch.Tensor,
    acc_out: torch.Tensor | None = None,
    softening2: float = 1e-3,
) -> torch.Tensor:
    N = pos_mass.shape[0]
    if acc_out is None:
        acc_out = torch.empty((N, 3), dtype=torch.float32, device=pos_mass.device)
    lib = load_hpc_lib()
    stream = torch.musa.current_stream(pos_mass.device).musa_stream
    rc = lib.s4000_nbody_tiled_fp32(
        acc_out.data_ptr(), pos_mass.data_ptr(), N, float(softening2), stream
    )
    if rc != 0:
        raise RuntimeError(f"s4000_nbody_tiled_fp32 failed: {rc}")
    return acc_out
