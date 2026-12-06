"""Adaptive geometric MUSA Graph capture-size budgeter for MTT S4000 (mp_22)."""

from __future__ import annotations

import os


def recommended_capture_sizes(max_batch: int = 64, max_graphs_per_layer: int = 12) -> list[int]:
    """Return compact geometric decode batch sizes to minimize the ~0.51 MiB/graph VRAM overhead."""
    base = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256]
    sizes = [s for s in base if s <= max_batch]
    if max_batch not in sizes:
        sizes.append(max_batch)
    return sizes[:max_graphs_per_layer]


def recommended_vllm_compilation_config(max_batch: int = 64) -> dict:
    """Drop-in vLLM compilation_config dict for MTT S4000."""
    return {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": recommended_capture_sizes(max_batch=max_batch),
    }


def apply_runtime_env_if_enabled() -> bool:
    """Opt-in runtime setup when S4000_OPT_ENABLE=1."""
    if os.environ.get("S4000_OPT_ENABLE", "0") != "1":
        return False
    # Encourage clean PCIe P2P placement hints and avoid unnecessary warmup stalls
    os.environ.setdefault("VLLM_MUSA_INT8_MOE_GEMV", "1")
    os.environ.setdefault("VLLM_MUSA_INT8_LINEAR_M1_GEMV", "1")
    return True
