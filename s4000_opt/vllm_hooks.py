"""Zero-intrusion opt-in runtime hooks for vLLM-MUSA on MTT S4000 (mp_22).

Note: Live A/B on vllm-musa 0.29.1 proved built-in C++ `vllm_c` fused_add_rms_norm
outperforms Python-ctypes dispatch by 0.6%-11.4%. Therefore RMSNorm hooking is kept
explicitly opt-in via `S4000_OPT_HOOK_RMSNORM=1` (for PyTorch eager / research),
while `S4000_OPT_ENABLE=1` applies zero-overhead proven runtime flags.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch_musa  # noqa: F401

_HOOK_STATS = {"fused_add_rmsnorm_calls": 0, "fallback_calls": 0, "installed": False}


def get_hook_stats() -> dict[str, Any]:
    return dict(_HOOK_STATS)


def install_vllm_hooks() -> bool:
    """Opt-in patch for vLLM RMSNorm.forward_native -> native mp_22 fused_add_rmsnorm."""
    if _HOOK_STATS["installed"]:
        return True
    try:
        from vllm.model_executor.layers.layernorm import RMSNorm
        from s4000_opt.ops import fused_add_rmsnorm
    except Exception:
        return False

    orig_forward_native = RMSNorm.forward_native

    def _s4000_forward_native(
        self: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ):
        if (
            residual is not None
            and getattr(self, "has_weight", True)
            and getattr(self, "weight", None) is not None
            and getattr(self, "variance_size_override", None) is None
            and x.device.type == "musa"
            and x.dtype in (torch.bfloat16, torch.float16)
            and residual.dtype == x.dtype
            and x.shape == residual.shape
            and x.shape[-1] % 8 == 0
            and x.is_contiguous()
            and residual.is_contiguous()
            and not torch.musa.is_current_stream_capturing()
        ):
            _HOOK_STATS["fused_add_rmsnorm_calls"] += 1
            out, res = fused_add_rmsnorm(x, residual, self.weight.data, eps=float(self.variance_epsilon))
            return out, res
        _HOOK_STATS["fallback_calls"] += 1
        return orig_forward_native(self, x, residual)

    RMSNorm.forward_native = _s4000_forward_native
    _HOOK_STATS["installed"] = True
    return True


def maybe_install_on_import() -> bool:
    if os.environ.get("S4000_OPT_HOOK_RMSNORM", "0") == "1":
        return install_vllm_hooks()
    return False
