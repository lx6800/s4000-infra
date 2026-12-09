"""Native MTT S4000 (mp_22) Paged INT8 KV Cache + GQA-Fused Split-K FlashDecoding Attention."""
from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
from typing import Tuple

import torch
import torch_musa  # noqa: F401

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_PATH = _CSRC_DIR / "s4000_int8_kv_attn.mu"
_LIB_PATH = _CSRC_DIR / "lib_s4000_int8_kv_attn.so"
_LIB: ctypes.CDLL | None = None

BLOCK_SIZE = 32
HEAD_DIM = 128


def load_int8_kv_lib(force_rebuild: bool = False) -> ctypes.CDLL:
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
    lib.s4000_quant_scatter_kv_int8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.s4000_quant_scatter_kv_int8.restype = ctypes.c_int

    lib.s4000_paged_int8_decode_attn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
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
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.s4000_paged_int8_decode_attn.restype = ctypes.c_int
    _LIB = lib
    return lib


def allocate_paged_int8_kv(
    num_blocks: int, num_kv_heads: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    k_cache = torch.empty((num_blocks, num_kv_heads, BLOCK_SIZE, HEAD_DIM), dtype=torch.int8, device=device)
    v_cache = torch.empty((num_blocks, num_kv_heads, BLOCK_SIZE, HEAD_DIM), dtype=torch.int8, device=device)
    k_scales = torch.empty((num_blocks, num_kv_heads, BLOCK_SIZE), dtype=torch.float32, device=device)
    v_scales = torch.empty((num_blocks, num_kv_heads, BLOCK_SIZE), dtype=torch.float32, device=device)
    return k_cache, v_cache, k_scales, v_scales


def quant_scatter_kv_int8(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    num_tokens, num_kv_heads, head_dim = k_new.shape
    assert head_dim == HEAD_DIM
    lib = load_int8_kv_lib()
    stream = torch.musa.current_stream(k_new.device).musa_stream
    rc = lib.s4000_quant_scatter_kv_int8(
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        k_scales.data_ptr(),
        v_scales.data_ptr(),
        k_new.data_ptr(),
        v_new.data_ptr(),
        slot_mapping.data_ptr(),
        num_tokens,
        num_kv_heads,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_quant_scatter_kv_int8 failed with musaError={rc}")


def paged_int8_decode_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_splits: int = 32,
    sm_scale: float | None = None,
    workspace: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    B, num_q_heads, head_dim = q.shape
    assert head_dim == HEAD_DIM
    num_kv_heads = k_cache.shape[1]
    max_blocks_per_seq = block_table.shape[1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    if workspace is None:
        out = torch.empty_like(q)
        pO = torch.empty((B, num_q_heads, num_splits, HEAD_DIM), dtype=torch.float32, device=q.device)
        pM = torch.empty((B, num_q_heads, num_splits), dtype=torch.float32, device=q.device)
        pL = torch.empty((B, num_q_heads, num_splits), dtype=torch.float32, device=q.device)
    else:
        out, pO, pM, pL = workspace

    lib = load_int8_kv_lib()
    stream = torch.musa.current_stream(q.device).musa_stream
    rc = lib.s4000_paged_int8_decode_attn(
        out.data_ptr(),
        pO.data_ptr(),
        pM.data_ptr(),
        pL.data_ptr(),
        q.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        k_scales.data_ptr(),
        v_scales.data_ptr(),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        B,
        num_q_heads,
        num_kv_heads,
        max_blocks_per_seq,
        num_splits,
        float(sm_scale),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"s4000_paged_int8_decode_attn failed with musaError={rc}")
    return out
