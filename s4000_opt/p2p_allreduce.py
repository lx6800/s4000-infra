"""Python wrapper for MTT S4000 (mp_22) Custom P2P AllReduce (1-Shot & 2-Shot)."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import torch
import torch_musa  # noqa: F401

_P2P_LIB: ctypes.CDLL | None = None


def _get_p2p_lib() -> ctypes.CDLL:
    global _P2P_LIB
    if _P2P_LIB is not None:
        return _P2P_LIB
    csrc = Path(__file__).resolve().parent / "csrc"
    src_mu = csrc / "s4000_p2p_allreduce.mu"
    out_so = csrc / "lib_s4000_p2p_ar.so"
    if not out_so.exists() or out_so.stat().st_mtime < src_mu.stat().st_mtime:
        mcc = os.path.join(os.environ.get("MUSA_HOME", "/usr/local/musa"), "bin", "mcc")
        subprocess.run(
            [mcc, "--offload-arch=mp_22", "-O3", "-fno-fast-math", "-shared", "-fPIC", str(src_mu), "-o", str(out_so)],
            check=True,
        )
    lib = ctypes.CDLL(str(out_so))
    lib.s4000_p2p_enable_group.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.s4000_p2p_enable_group.restype = ctypes.c_int
    lib.s4000_p2p_allreduce_1shot_bf16.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int, ctypes.c_int64,
    ]
    lib.s4000_p2p_allreduce_1shot_bf16.restype = ctypes.c_int
    lib.s4000_p2p_allreduce_2shot_bf16.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int, ctypes.c_int64, ctypes.c_int,
    ]
    lib.s4000_p2p_allreduce_2shot_bf16.restype = ctypes.c_int
    _P2P_LIB = lib
    return lib


class S4000P2PAllReduce:
    """Topology-aware P2P AllReduce for 2 / 4 / 8x MTT S4000 (auto-selects 1-Shot vs 2-Shot)."""

    def __init__(self, device_ids: list[int]) -> None:
        assert len(device_ids) in (2, 4, 8), "world_size must be 2, 4, or 8"
        self.device_ids = list(device_ids)
        self.world_size = len(device_ids)
        self.lib = _get_p2p_lib()
        self._c_devs = (ctypes.c_int * self.world_size)(*self.device_ids)
        rc = self.lib.s4000_p2p_enable_group(self._c_devs, self.world_size)
        if rc != 0:
            raise RuntimeError(f"s4000_p2p_enable_group failed: musaError={rc}")
        self.streams = [torch.musa.Stream(device=f"musa:{d}") for d in self.device_ids]
        self._c_streams = (ctypes.c_void_p * self.world_size)(*[s.musa_stream for s in self.streams])

    def all_reduce_bf16(self, inputs: list[torch.Tensor], outputs: list[torch.Tensor]) -> str:
        """Execute auto-routed P2P AllReduce on BF16 tensors across all devices in the group."""
        w = self.world_size
        assert len(inputs) == w and len(outputs) == w
        numel = inputs[0].numel()
        n_bytes = numel * 2
        c_ins = (ctypes.c_void_p * w)(*[t.data_ptr() for t in inputs])
        c_outs = (ctypes.c_void_p * w)(*[t.data_ptr() for t in outputs])

        # Measured S4000 crossover: 1-Shot wins for 2-GPU everywhere and <= 1MB on 4-GPU / <= 256KB on 8-GPU
        use_1shot = (w == 2) or (w == 4 and n_bytes <= 1024 * 1024) or (w == 8 and n_bytes <= 256 * 1024)
        if use_1shot:
            rc = self.lib.s4000_p2p_allreduce_1shot_bf16(self._c_devs, c_ins, c_outs, self._c_streams, w, numel)
            mode = "1shot"
        else:
            rc = self.lib.s4000_p2p_allreduce_2shot_bf16(self._c_devs, c_ins, c_outs, self._c_streams, w, numel, 0)
            mode = "2shot_kern"
        if rc != 0:
            raise RuntimeError(f"s4000_p2p_allreduce ({mode}) failed: musaError={rc}")
        return mode

    def synchronize(self) -> None:
        for d in self.device_ids:
            torch.musa.synchronize(d)
