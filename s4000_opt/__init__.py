"""s4000-opt: Open-source inference, quantization, DiT, raytracing & systems infra for MTT S4000 (mp_22)."""

from s4000_opt.graph_budget import (
    apply_runtime_env_if_enabled,
    recommended_capture_sizes,
    recommended_vllm_compilation_config,
)

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "apply_runtime_env_if_enabled",
    "recommended_capture_sizes",
    "recommended_vllm_compilation_config",
]

apply_runtime_env_if_enabled()
