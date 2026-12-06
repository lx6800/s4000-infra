#!/usr/bin/env python3
"""Phase 3A: Realistic Multi-Op Deep-Model MUSA Graph Active Handle Limit Stress Test on mp_22.

Captures realistic multi-op Transformer-layer-like subgraphs (16 ops/graph) up to 2,600 active handles
(covering a 48-layer model x 51 piecewise capture sizes = 2,499 handles) to measure exact driver limit,
capture slowdown, VRAM footprint, and replay latency.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def main() -> None:
    device = "musa:0"
    torch.musa.set_device(device)
    torch.musa.empty_cache()
    free0, _ = torch.musa.mem_get_info(device)

    x = torch.randn((16, 4096), dtype=torch.bfloat16, device=device)
    w = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)

    def layer_subgraph():
        h = x
        for _ in range(15):
            h = h + 0.001
        torch.matmul(h, w, out=out)

    # Warmup
    for _ in range(5):
        layer_subgraph()
    torch.musa.synchronize(device)

    graphs = []
    pool = torch.musa.graph_pool_handle()
    milestones = []
    failure = None
    step = 200
    max_graphs = 2600

    print(f"=== Phase 3A: Deep-Model Multi-Op MUSA Graph Handle Stress (16 ops/graph, up to {max_graphs}) ===", flush=True)
    try:
        for _ in range(0, max_graphs, step):
            t0 = time.perf_counter()
            for _ in range(step):
                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g, pool=pool):
                    layer_subgraph()
                graphs.append(g)
            torch.musa.synchronize(device)
            cap_ms = (time.perf_counter() - t0) * 1000.0

            # Replay 48 distinct graphs back-to-back (simulating 1 forward pass of a 48-layer piecewise model)
            n = len(graphs)
            win = min(48, n)
            tw0 = time.perf_counter()
            for k in range(win):
                graphs[n - 1 - k].replay()
            torch.musa.synchronize(device)
            replay48_ms = (time.perf_counter() - tw0) * 1000.0

            # Also replay oldest 48 graphs (0..47) to expose LRU eviction/thrashing!
            to0 = time.perf_counter()
            for k in range(win):
                graphs[k].replay()
            torch.musa.synchronize(device)
            replay_old48_ms = (time.perf_counter() - to0) * 1000.0

            free_now, _ = torch.musa.mem_get_info(device)
            vram_mib = round((free0 - free_now) / (1024**2), 1)
            row = {
                "active_graphs": n,
                "capture_ms_per_graph": round(cap_ms / step, 3),
                "vram_delta_mib": vram_mib,
                "replay_newest48_ms": round(replay48_ms, 3),
                "replay_oldest48_ms": round(replay_old48_ms, 3),
            }
            milestones.append(row)
            print(
                f"  active={n:4d} | cap={row['capture_ms_per_graph']:6.3f} ms/g | vram=+{vram_mib:7.1f} MiB "
                f"| replay_new48={replay48_ms:6.2f} ms | replay_old48={replay_old48_ms:6.2f} ms",
                flush=True,
            )
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc} (at {len(graphs)} graphs)"
        print(f"  [LIMIT HIT] {failure}", flush=True)
    finally:
        n_cap = len(graphs)
        graphs.clear()
        del pool, x, w, out
        gc.collect()
        torch.musa.empty_cache()

    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ops_per_graph": 16,
        "max_captured": n_cap,
        "failure": failure,
        "milestones": milestones,
    }
    Path("results/phase3a_deep_graph_cap.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("Saved to results/phase3a_deep_graph_cap.json")


if __name__ == "__main__":
    main()
