"""Native MTT S4000 (mp_22) Monte Carlo Path Tracing Raytracer (no RT cores, multi-GPU tile scaling)."""
from __future__ import annotations

import ctypes
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_raytracer.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_raytracer.so"
_LIB: ctypes.CDLL | None = None


def load_raytracer_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_pathtrace_tile.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.s4000_pathtrace_tile.restype = ctypes.c_int
    _LIB = lib
    return lib


def launch_pathtrace_strided(
    width: int,
    height: int,
    y_offset: int,
    y_stride: int,
    spp: int = 64,
    max_bounces: int = 8,
    device: torch.device = torch.device("musa:0"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch strided-scanline path tracing asynchronously (caller synchronizes across GPUs)."""
    lib = load_raytracer_lib()
    torch.musa.set_device(device)
    num_rows = (height - 1 - y_offset) // y_stride + 1
    rgb = torch.empty((num_rows, width, 3), dtype=torch.uint8, device=device)
    counter = torch.zeros((1,), dtype=torch.int64, device=device)
    stream = torch.musa.current_stream(device).musa_stream
    rc = lib.s4000_pathtrace_tile(
        rgb.data_ptr(), counter.data_ptr(), width, height, y_offset, y_stride, spp, max_bounces, stream
    )
    if rc != 0:
        raise RuntimeError(f"s4000_pathtrace_tile failed with musaError={rc}")
    return rgb, counter


def render_tile(
    width: int,
    height: int,
    y_offset: int = 0,
    y_stride: int = 1,
    spp: int = 64,
    max_bounces: int = 8,
    device: torch.device = torch.device("musa:0"),
) -> Tuple[torch.Tensor, int]:
    rgb, counter = launch_pathtrace_strided(width, height, y_offset, y_stride, spp, max_bounces, device)
    torch.musa.synchronize(device)
    return rgb, int(counter.item())


def save_rgb_png(rgb_cpu: torch.Tensor, path: str | Path) -> None:
    """Zero-dependency pure-Python PNG writer for [H, W, 3] uint8 tensor."""
    H, W, C = rgb_cpu.shape
    assert C == 3 and rgb_cpu.dtype == torch.uint8
    raw = rgb_cpu.contiguous().numpy().tobytes()
    stride = W * 3
    scanlines = bytearray()
    for y in range(H):
        scanlines.append(0)  # filter type 0 (None)
        scanlines.extend(raw[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(scanlines), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(png)
