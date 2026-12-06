"""MUPTI / PrivateUse1 kernel profiling helper for MTT S4000."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch_musa  # noqa: F401


def run_builtin_profile(device: str = "musa:0", hidden_size: int = 5120, tokens: int = 128, output: str | None = None) -> dict[str, Any]:
    """Profile a representative Transformer MLP + Norm block via PrivateUse1 MUPTI profiler."""
    torch.musa.set_device(device)
    x = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    r = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    w_norm = torch.ones((hidden_size,), dtype=torch.bfloat16, device=device)
    w_up = torch.randn((hidden_size, 2 * 13824), dtype=torch.bfloat16, device=device)
    w_down = torch.randn((13824, hidden_size), dtype=torch.bfloat16, device=device)

    def step():
        h = x + r
        hf = h.float()
        normed = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_norm.float()).to(torch.bfloat16)
        gu = torch.matmul(normed, w_up)
        g, u = gu.chunk(2, dim=-1)
        act = torch.nn.functional.silu(g) * u
        return torch.matmul(act, w_down)

    for _ in range(5):
        step()
    torch.musa.synchronize(device)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if hasattr(torch.profiler.ProfilerActivity, "PrivateUse1"):
        activities.append(torch.profiler.ProfilerActivity.PrivateUse1)
    elif hasattr(torch.profiler.ProfilerActivity, "MUSA"):
        activities.append(torch.profiler.ProfilerActivity.MUSA)

    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        for _ in range(5):
            step()
        torch.musa.synchronize(device)

    table = prof.key_averages().table(sort_by="self_privateuse1_time_total" if hasattr(torch.profiler.ProfilerActivity, "PrivateUse1") else "cpu_time_total", row_limit=15)
    events = []
    for evt in prof.key_averages():
        dev_us = getattr(evt, "self_privateuse1_time_total", getattr(evt, "self_device_time_total", 0.0))
        events.append(
            {
                "name": evt.key,
                "count": evt.count,
                "self_device_time_us": round(float(dev_us), 2),
                "self_cpu_time_us": round(float(evt.self_cpu_time_total), 2),
            }
        )
    events.sort(key=lambda e: e["self_device_time_us"], reverse=True)
    report = {
        "device": device,
        "tokens": tokens,
        "hidden_size": hidden_size,
        "top_kernels": events[:20],
        "table": table,
    }
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
