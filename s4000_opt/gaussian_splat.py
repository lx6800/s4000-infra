"""Native MTT S4000 (mp_22) Tile-Based 3D Gaussian Splatting (3DGS) Forward Rasterizer."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_3dgs_rasterizer.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_3dgs.so"
_LIB: ctypes.CDLL | None = None


def load_3dgs_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_gs_project.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_gs_project.restype = ctypes.c_int

    lib.s4000_gs_emit_tile_pairs.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_gs_emit_tile_pairs.restype = ctypes.c_int

    lib.s4000_gs_find_tile_ranges.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.s4000_gs_find_tile_ranges.restype = ctypes.c_int

    lib.s4000_gs_render_tiles.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.s4000_gs_render_tiles.restype = ctypes.c_int
    _LIB = lib
    return lib


def rasterize_3dgs(
    means3d: torch.Tensor,
    scales3d: torch.Tensor,
    quats: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    view_mat: torch.Tensor,
    width: int = 1920,
    height: int = 1080,
    fx: float = 1100.0,
    fy: float = 1100.0,
) -> Tuple[torch.Tensor, int]:
    """Run full 4-stage tile-based 3DGS forward rasterization on MTT S4000."""
    dev = means3d.device
    N = means3d.shape[0]
    grid_x = (width + 15) // 16
    grid_y = (height + 15) // 16
    num_tiles = grid_x * grid_y
    cx, cy = width * 0.5, height * 0.5

    lib = load_3dgs_lib()
    stream = torch.musa.current_stream(dev).musa_stream

    means2d = torch.empty((N, 2), dtype=torch.float32, device=dev)
    conics = torch.empty((N, 3), dtype=torch.float32, device=dev)
    depths = torch.empty((N,), dtype=torch.float32, device=dev)
    radii = torch.empty((N,), dtype=torch.int32, device=dev)
    tiles_touch = torch.empty((N,), dtype=torch.int32, device=dev)

    rc = lib.s4000_gs_project(
        means2d.data_ptr(), conics.data_ptr(), depths.data_ptr(), radii.data_ptr(), tiles_touch.data_ptr(),
        means3d.data_ptr(), scales3d.data_ptr(), quats.data_ptr(), view_mat.data_ptr(),
        N, width, height, fx, fy, cx, cy, grid_x, grid_y, stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_gs_project failed: {rc}")

    offsets = torch.cumsum(tiles_touch.to(torch.int64), dim=0)
    num_pairs = int(offsets[-1].item())

    rgb = torch.empty((height, width, 3), dtype=torch.uint8, device=dev)
    tile_ranges = torch.zeros((num_tiles, 2), dtype=torch.int32, device=dev)

    if num_pairs > 0:
        keys = torch.empty((num_pairs,), dtype=torch.int64, device=dev)
        vals = torch.empty((num_pairs,), dtype=torch.int32, device=dev)
        rc = lib.s4000_gs_emit_tile_pairs(
            keys.data_ptr(), vals.data_ptr(),
            means2d.data_ptr(), depths.data_ptr(), radii.data_ptr(), offsets.data_ptr(),
            N, grid_x, grid_y, stream,
        )
        if rc != 0:
            raise RuntimeError(f"s4000_gs_emit_tile_pairs failed: {rc}")

        sorted_keys, order = torch.sort(keys)
        sorted_vals = vals[order].contiguous()

        rc = lib.s4000_gs_find_tile_ranges(tile_ranges.data_ptr(), sorted_keys.data_ptr(), num_pairs, stream)
        if rc != 0:
            raise RuntimeError(f"s4000_gs_find_tile_ranges failed: {rc}")

        rc = lib.s4000_gs_render_tiles(
            rgb.data_ptr(), tile_ranges.data_ptr(), sorted_vals.data_ptr(),
            means2d.data_ptr(), conics.data_ptr(), colors.data_ptr(), opacities.data_ptr(),
            width, height, grid_x, grid_y, stream,
        )
        if rc != 0:
            raise RuntimeError(f"s4000_gs_render_tiles failed: {rc}")

    return rgb, num_pairs
