"""Production Multi-Process Hardened s4000_commx (MUSA 5.2 Offset-Safe IPC P2P AllReduce)."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_commx.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_commx.so"
_LIB: ctypes.CDLL | None = None

COMMX_ERR_NAMES = {
    0: "COMMX_OK",
    -101: "COMMX_ERR_NULL_PTR",
    -102: "COMMX_ERR_BAD_RANK",
    -103: "COMMX_ERR_MISALIGNED",
    -104: "COMMX_ERR_NOT_DEVICE_PTR",
    -105: "COMMX_ERR_WRONG_DEVICE",
    -106: "COMMX_ERR_OUT_OF_BOUNDS",
    -107: "COMMX_ERR_P2P_UNSUPPORTED",
    -108: "COMMX_ERR_BAD_COUNT",
    -109: "COMMX_ERR_DRIVER",
}


def load_commx_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
            "-L/usr/local/musa/lib",
            "-lmusa",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(_LIB_PATH))

    lib.s4000_commx_validate_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
    lib.s4000_commx_validate_ptr.restype = ctypes.c_int

    lib.s4000_commx_ipc_export.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.s4000_commx_ipc_export.restype = ctypes.c_int

    lib.s4000_commx_ipc_import.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.s4000_commx_ipc_import.restype = ctypes.c_int

    lib.s4000_commx_ipc_close.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.s4000_commx_ipc_close.restype = ctypes.c_int

    lib.s4000_commx_allreduce_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.s4000_commx_allreduce_bf16.restype = ctypes.c_int
    _LIB = lib
    return lib


class CommxIpcGroup:
    """Multi-process offset-safe MUSA 5.2 IPC AllReduce communicator."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        local_device: int,
        max_bytes: int = 32 * 1024 * 1024,
        group: Any = None,
    ) -> None:
        self.lib = load_commx_lib()
        self.rank = rank
        self.world_size = world_size
        self.local_device = local_device
        self.max_bytes = max_bytes
        self.epoch = ctypes.c_uint64(0)
        self._opened_bases: List[int] = []

        torch.musa.set_device(local_device)
        dev = torch.device(f"musa:{local_device}")

        # Allocate persistent symmetric IPC buffers with an explicit +4096 B sub-slice offset
        # to continuously exercise the MUSA 5.2 muMemGetAddressRange_v2 base+offset IPC fix!
        pad_elems = 2048  # 4096 bytes (16-byte aligned)
        self._input_raw = torch.empty((pad_elems + max_bytes // 2,), dtype=torch.bfloat16, device=dev)
        self._scratch_raw = torch.empty((pad_elems + max_bytes // 2,), dtype=torch.bfloat16, device=dev)
        self.input_buf = self._input_raw[pad_elems:]
        self.scratch_buf = self._scratch_raw[pad_elems:]
        self.signal_buf = torch.zeros((8,), dtype=torch.int64, device=dev)
        torch.musa.synchronize(dev)

        def export_tensor(t: torch.Tensor, req_bytes: int) -> Dict[str, Any]:
            handle = ctypes.create_string_buffer(64)
            offset = ctypes.c_uint64(0)
            base_sz = ctypes.c_uint64(0)
            rc = self.lib.s4000_commx_ipc_export(
                t.data_ptr(), local_device, req_bytes, handle, ctypes.byref(offset), ctypes.byref(base_sz)
            )
            if rc != 0:
                raise RuntimeError(f"commx_ipc_export failed: {COMMX_ERR_NAMES.get(rc, rc)}")
            return {
                "dev": local_device,
                "handle": handle.raw,
                "offset": int(offset.value),
                "base_size": int(base_sz.value),
                "req_bytes": req_bytes,
            }

        my_meta = {
            "rank": rank,
            "in": export_tensor(self.input_buf, max_bytes),
            "sc": export_tensor(self.scratch_buf, max_bytes),
            "sig": export_tensor(self.signal_buf, 64),
        }
        self.local_in_offset = my_meta["in"]["offset"]

        all_meta: List[Dict[str, Any]] = [None] * world_size  # type: ignore
        dist.all_gather_object(all_meta, my_meta, group=group)

        self._peer_in_arr = (ctypes.c_void_p * world_size)()
        self._peer_sc_arr = (ctypes.c_void_p * world_size)()
        self._peer_sig_arr = (ctypes.c_void_p * world_size)()

        for r in range(world_size):
            m = all_meta[r]
            if r == rank:
                self._peer_in_arr[r] = self.input_buf.data_ptr()
                self._peer_sc_arr[r] = self.scratch_buf.data_ptr()
                self._peer_sig_arr[r] = self.signal_buf.data_ptr()
            else:
                for kind, arr in [("in", self._peer_in_arr), ("sc", self._peer_sc_arr), ("sig", self._peer_sig_arr)]:
                    info = m[kind]
                    base_ptr = ctypes.c_void_p(0)
                    eff_ptr = ctypes.c_void_p(0)
                    hbuf = ctypes.create_string_buffer(info["handle"], 64)
                    rc = self.lib.s4000_commx_ipc_import(
                        local_device,
                        info["dev"],
                        hbuf,
                        info["offset"],
                        info["base_size"],
                        info["req_bytes"],
                        ctypes.byref(base_ptr),
                        ctypes.byref(eff_ptr),
                    )
                    if rc != 0:
                        raise RuntimeError(f"commx_ipc_import(rank={rank}, peer={r}, kind={kind}) failed: {rc}")
                    self._opened_bases.append(int(base_ptr.value))
                    arr[r] = eff_ptr.value

        dist.barrier(group=group)

    def allreduce_bf16(
        self,
        numel: int,
        out: torch.Tensor,
        force_mode: int = 0,
        validate_ptrs: bool = False,
    ) -> None:
        stream = torch.musa.current_stream(self.local_device).musa_stream
        rc = self.lib.s4000_commx_allreduce_bf16(
            out.data_ptr(),
            self.scratch_buf.data_ptr(),
            self._peer_in_arr,
            self._peer_sc_arr,
            self._peer_sig_arr,
            self.local_device,
            self.rank,
            self.world_size,
            numel,
            ctypes.byref(self.epoch),
            force_mode,
            1 if validate_ptrs else 0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"s4000_commx_allreduce_bf16 failed: {COMMX_ERR_NAMES.get(rc, rc)}")

    def close(self) -> None:
        for base in self._opened_bases:
            self.lib.s4000_commx_ipc_close(self.local_device, ctypes.c_void_p(base))
        self._opened_bases.clear()
