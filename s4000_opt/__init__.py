"""s4000-opt: Full-stack NVIDIA-parity native mp_22 AI, 3DGS, Raytracing, HPC & systems infra for MTT S4000."""

from s4000_opt.graph_budget import (
    apply_runtime_env_if_enabled,
    recommended_capture_sizes,
    recommended_vllm_compilation_config,
)

__version__ = "0.3.0"
__all__ = [
    "__version__",
    "apply_runtime_env_if_enabled",
    "recommended_capture_sizes",
    "recommended_vllm_compilation_config",
]

apply_runtime_env_if_enabled()
