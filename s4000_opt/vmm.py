"""Native MUSA VMM sleep_mode allocator & offset-safe MUSA 5.2 IPC helpers for MTT S4000."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_VMM_LIB: ctypes.CDLL | None = None


class VmmHandle(ctypes.Structure):
    _fields_ = [
        ("dptr", ctypes.c_uint64),
        ("padded_size", ctypes.c_size_t),
        ("granularity", ctypes.c_size_t),
        ("device_id", ctypes.c_int),
        ("alloc_handle", ctypes.c_uint64),
        ("mapped", ctypes.c_int),
    ]


def _get_vmm_lib() -> ctypes.CDLL:
    global _VMM_LIB
    if _VMM_LIB is not None:
        return _VMM_LIB
    csrc = Path(__file__).resolve().parent / "csrc"
    src_mu = csrc / "s4000_vmm_ipc.mu"
    out_so = csrc / "lib_s4000_vmm_ipc.so"
    if not out_so.exists() or out_so.stat().st_mtime < src_mu.stat().st_mtime:
        mcc = os.path.join(os.environ.get("MUSA_HOME", "/usr/local/musa"), "bin", "mcc")
        subprocess.run(
            [mcc, "--offload-arch=mp_22", "-O3", "-shared", "-fPIC", str(src_mu), "-lmusa", "-o", str(out_so)],
            check=True,
        )
    lib = ctypes.CDLL(str(out_so))
    lib.s4000_vmm_alloc.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(VmmHandle)]
    lib.s4000_vmm_sleep.argtypes = [ctypes.POINTER(VmmHandle)]
    lib.s4000_vmm_wake.argtypes = [ctypes.POINTER(VmmHandle), ctypes.c_int, ctypes.c_void_p]
    lib.s4000_vmm_free.argtypes = [ctypes.POINTER(VmmHandle)]
    lib.s4000_ipc_export.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    _VMM_LIB = lib
    return lib


class S4000VmmBuffer:
    """Virtual-address-preserving MUSA VMM buffer supporting zero-graph-recapture sleep()/wake()."""

    def __init__(self, device_id: int, size_bytes: int) -> None:
        self.lib = _get_vmm_lib()
        self.handle = VmmHandle()
        rc = self.lib.s4000_vmm_alloc(device_id, size_bytes, ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"s4000_vmm_alloc failed: MUresult={rc}")

    @property
    def data_ptr(self) -> int:
        return int(self.handle.dptr)

    @property
    def padded_size(self) -> int:
        return int(self.handle.padded_size)

    def sleep(self) -> None:
        rc = self.lib.s4000_vmm_sleep(ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"s4000_vmm_sleep failed: MUresult={rc}")

    def wake(self, zero_async: bool = True) -> None:
        stream_ptr = torch.musa.current_stream(self.handle.device_id).musa_stream
        rc = self.lib.s4000_vmm_wake(ctypes.byref(self.handle), 1 if zero_async else 0, ctypes.c_void_p(stream_ptr))
        if rc != 0:
            raise RuntimeError(f"s4000_vmm_wake failed: MUresult={rc}")

    def free(self) -> None:
        self.lib.s4000_vmm_free(ctypes.byref(self.handle))

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


def export_offset_safe_ipc(tensor: torch.Tensor) -> dict:
    """Export MUSA 5.2 IPC handle with base + byte_offset via muMemGetAddressRange_v2."""
    lib = _get_vmm_lib()
    handle_buf = ctypes.create_string_buffer(64)
    base = ctypes.c_uint64(0)
    size = ctypes.c_uint64(0)
    offset = ctypes.c_uint64(0)
    rc = lib.s4000_ipc_export(
        ctypes.c_void_p(tensor.data_ptr()),
        handle_buf,
        ctypes.byref(base),
        ctypes.byref(size),
        ctypes.byref(offset),
    )
    if rc != 0:
        raise RuntimeError(f"s4000_ipc_export failed rc={rc}")
    return {
        "handle_bytes": handle_buf.raw,
        "base_ptr": int(base.value),
        "alloc_size": int(size.value),
        "byte_offset": int(offset.value),
    }
