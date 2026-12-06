#!/usr/bin/env python3
"""Phase 1 Microbenchmark: Eager vs MUSA Graph Launch Cliff & Active Graph Handle Limit on mp_22."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def bench_launch_cliff(device: str = "musa:0") -> list[dict]:
    """Compare Eager launch vs MUSA Graph replay for chains of tiny Decode-sized ops."""
    op_counts = [10, 50, 100, 200, 500]
    rows = []
    for n_ops in op_counts:
        x = torch.randn((1, 4096), dtype=torch.bfloat16, device=device)
        y = torch.empty_like(x)

        def eager_chain():
            t = x
            for _ in range(n_ops):
                t = t + 0.001
            y.copy_(t)

        # Warmup eager
        for _ in range(10):
            eager_chain()
        torch.musa.synchronize()

        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            eager_chain()
        torch.musa.synchronize()
        eager_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Capture MUSA Graph
        g = torch.musa.MUSAGraph()
        static_x = x.clone()
        static_y = torch.empty_like(x)

        s = torch.musa.Stream(device=device)
        s.wait_stream(torch.musa.current_stream(device))
        with torch.musa.stream(s):
            for _ in range(3):
                t = static_x
                for _ in range(n_ops):
                    t = t + 0.001
                static_y.copy_(t)
        torch.musa.current_stream(device).wait_stream(s)
        torch.musa.synchronize()

        with torch.musa.graph(g):
            t = static_x
            for _ in range(n_ops):
                t = t + 0.001
            static_y.copy_(t)
        torch.musa.synchronize()

        for _ in range(10):
            g.replay()
        torch.musa.synchronize()

        t0 = time.perf_counter()
        iters_g = 200
        for _ in range(iters_g):
            g.replay()
        torch.musa.synchronize()
        graph_ms = (time.perf_counter() - t0) * 1000.0 / iters_g

        rows.append(
            {
                "n_ops": n_ops,
                "eager_total_ms": round(eager_ms, 4),
                "eager_us_per_op": round(eager_ms * 1000.0 / n_ops, 2),
                "graph_total_ms": round(graph_ms, 4),
                "graph_us_per_op": round(graph_ms * 1000.0 / n_ops, 2),
                "speedup": round(eager_ms / max(graph_ms, 1e-6), 2),
            }
        )
        del g, x, y, static_x, static_y
        gc.collect()
        torch.musa.empty_cache()
    return rows


def bench_graph_handle_limit(device: str = "musa:0", max_graphs: int = 2400, step: int = 100) -> dict:
    """Capture up to max_graphs active MUSAGraphs to probe driver handle limit, thrashing cliff, and VRAM cost."""
    torch.musa.set_device(device)
    torch.musa.empty_cache()
    free0, total0 = torch.musa.mem_get_info(device)

    static_in = torch.randn((1, 4096), dtype=torch.bfloat16, device=device)
    static_out = torch.empty_like(static_in)
    # Warmup allocator & kernel
    for _ in range(5):
        torch.add(static_in, 1.0, out=static_out)
    torch.musa.synchronize()

    graphs = []
    pool = torch.musa.graph_pool_handle()
    milestones = []
    failure = None

    try:
        for batch_start in range(0, max_graphs, step):
            t0 = time.perf_counter()
            for _ in range(step):
                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g, pool=pool):
                    torch.add(static_in, 1.0, out=static_out)
                graphs.append(g)
            torch.musa.synchronize()
            cap_ms = (time.perf_counter() - t0) * 1000.0

            # Measure replay latency on first graph, middle graph, and latest graph
            sample_indices = sorted(set([0, len(graphs) // 2, len(graphs) - 1]))
            replay_us = {}
            for idx in sample_indices:
                # 5 replays each
                tr0 = time.perf_counter()
                for _ in range(5):
                    graphs[idx].replay()
                torch.musa.synchronize()
                replay_us[str(idx)] = round((time.perf_counter() - tr0) * 1e6 / 5.0, 2)

            # Also replay a window of 32 distinct graphs back-to-back to catch LRU thrashing
            win = min(32, len(graphs))
            tw0 = time.perf_counter()
            for k in range(win):
                graphs[len(graphs) - 1 - k].replay()
            torch.musa.synchronize()
            window_avg_us = round((time.perf_counter() - tw0) * 1e6 / win, 2)

            free_now, _ = torch.musa.mem_get_info(device)
            vram_delta_mib = round((free0 - free_now) / (1024**2), 1)
            row = {
                "active_graphs": len(graphs),
                "capture_step_ms": round(cap_ms, 2),
                "capture_ms_per_graph": round(cap_ms / step, 3),
                "vram_delta_mib": vram_delta_mib,
                "replay_us_samples": replay_us,
                "window32_avg_replay_us": window_avg_us,
            }
            milestones.append(row)
            print(
                f"  active={len(graphs):4d} | cap={row['capture_ms_per_graph']:6.3f} ms/graph "
                f"| vram=+{vram_delta_mib:7.1f} MiB | replay(win32)={window_avg_us:7.1f} us "
                f"| replay(0)={replay_us['0']:7.1f} us",
                flush=True,
            )
            # Stop early if replay latency blows up > 50x or capture takes > 500ms/graph
            if row["capture_ms_per_graph"] > 500.0:
                failure = f"Stopped early at {len(graphs)} graphs due to severe capture slowdown ({row['capture_ms_per_graph']} ms/graph)"
                break
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc} (at {len(graphs)} active graphs)"
        print(f"  [LIMIT HIT] {failure}", flush=True)
    finally:
        n_captured = len(graphs)
        graphs.clear()
        del pool, static_in, static_out
        gc.collect()
        torch.musa.empty_cache()

    return {
        "max_requested": max_graphs,
        "max_captured": n_captured,
        "failure": failure,
        "milestones": milestones,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--max-graphs", type=int, default=2400)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("-o", "--output", default="results/phase1_launch_and_graph.json")
    args = parser.parse_args()

    props = torch.musa.get_device_properties(args.device)
    cap = torch.musa.get_device_capability(args.device)
    print(f"Running Phase 1 Launch & Graph Stress on {args.device}: {props.name} (mp_{cap[0]}{cap[1]})")

    launch_rows = bench_launch_cliff(args.device)
    print("\n--- Eager vs MUSA Graph Launch Cliff ---")
    for r in launch_rows:
        print(
            f"  ops={r['n_ops']:3d} | eager={r['eager_us_per_op']:6.2f} us/op "
            f"| graph={r['graph_us_per_op']:5.2f} us/op | speedup={r['speedup']:5.2f}x"
        )

    print(f"\n--- MUSA Graph Active Handle Limit Stress (up to {args.max_graphs}) ---")
    graph_stress = bench_graph_handle_limit(args.device, max_graphs=args.max_graphs, step=args.step)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": args.device,
        "gpu_name": props.name,
        "arch": f"mp_{cap[0]}{cap[1]}",
        "launch_cliff": launch_rows,
        "graph_handle_stress": graph_stress,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
