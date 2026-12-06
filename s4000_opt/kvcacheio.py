"""Python wrapper for MTT S4000 (mp_22) PCIe Gen5 KV-Cache Offload Engine (musa_kvcacheio)."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_KV_LIB: ctypes.CDLL | None = None


def _get_kv_lib() -> ctypes.CDLL:
    global _KV_LIB
    if _KV_LIB is not None:
        return _KV_LIB
    csrc = Path(__file__).resolve().parent / "csrc"
    src_mu = csrc / "kvcacheio_kernels.mu"
    out_so = csrc / "lib_s4000_kvcacheio.so"
    if not out_so.exists() or out_so.stat().st_mtime < src_mu.stat().st_mtime:
        mcc = os.path.join(os.environ.get("MUSA_HOME", "/usr/local/musa"), "bin", "mcc")
        subprocess.run(
            [mcc, "--offload-arch=mp_22", "-O3", "-fno-fast-math", "-shared", "-fPIC", str(src_mu), "-o", str(out_so)],
            check=True,
        )
    lib = ctypes.CDLL(str(out_so))
    for fn_name in ("s4000_kv_offload_d2h", "s4000_kv_reload_h2d"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
    _KV_LIB = lib
    return lib


class S4000KVCacheIO:
    """Per-device uint4 GPU Gather/Scatter + contiguous PCIe Gen5 DMA offload engine."""

    def __init__(self, device_id: int, max_pages: int, page_bytes: int) -> None:
        assert page_bytes % 16 == 0, "page_bytes must be a multiple of 16 (uint4)"
        self.device_id = device_id
        self.device = f"musa:{device_id}"
        self.max_pages = max_pages
        self.page_bytes = page_bytes
        self.lib = _get_kv_lib()
        with torch.musa.device(device_id):
            self.staging = torch.empty((max_pages, page_bytes), dtype=torch.uint8, device=self.device)
            self.stream = torch.musa.Stream(device=self.device)

    def offload_d2h(self, gpu_pool: torch.Tensor, page_indices: torch.Tensor, host_dst_pinned: torch.Tensor) -> None:
        n = int(page_indices.numel())
        assert n <= self.max_pages
        assert host_dst_pinned.is_pinned()
        rc = self.lib.s4000_kv_offload_d2h(
            self.device_id,
            host_dst_pinned.data_ptr(),
            self.staging.data_ptr(),
            gpu_pool.data_ptr(),
            page_indices.data_ptr(),
            n,
            self.page_bytes,
            self.stream.musa_stream,
        )
        if rc != 0:
            raise RuntimeError(f"s4000_kv_offload_d2h failed: musaError={rc}")

    def reload_h2d(self, gpu_pool: torch.Tensor, page_indices: torch.Tensor, host_src_pinned: torch.Tensor) -> None:
        n = int(page_indices.numel())
        assert n <= self.max_pages
        assert host_src_pinned.is_pinned()
        rc = self.lib.s4000_kv_reload_h2d(
            self.device_id,
            gpu_pool.data_ptr(),
            self.staging.data_ptr(),
            host_src_pinned.data_ptr(),
            page_indices.data_ptr(),
            n,
            self.page_bytes,
            self.stream.musa_stream,
        )
        if rc != 0:
            raise RuntimeError(f"s4000_kv_reload_h2d failed: musaError={rc}")

    def synchronize(self) -> None:
        self.stream.synchronize()
