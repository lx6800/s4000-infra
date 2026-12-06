#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/9] s4000-opt doctor & profile ==="
s4000-opt doctor -o results/doctor_8x_s4000.json
s4000-opt profile --device musa:0 --tokens 128 --hidden-size 5120 -o results/profile_mlp_128.json

echo "=== [2/9] Phase 1A: Roofline (GDDR6 / GEMM / M-sweep) ==="
python3 benchmarks/phase1_roofline.py --device musa:0 -o results/phase1_roofline.json

echo "=== [3/9] Phase 1B: L2 Graph-Batched, INT8 Roofline & Exhaustive 65536 Audit ==="
python3 benchmarks/phase1_l2_and_int8.py -o results/phase1_l2_int8_exhaustive.json

echo "=== [4/9] Phase 1C: Eager-vs-Graph Launch Cliff & Graph Handle Limit ==="
python3 benchmarks/phase1_launch_and_graph.py --device musa:0 --max-graphs 2400 --step 200 -o results/phase1_launch_and_graph.json

echo "=== [5/9] Phase 1D: 8x8 P2P, PCIe Gen5 DMA & 2/4/8-GPU MCCL ==="
python3 benchmarks/phase1_comm_and_pcie.py -o results/phase1_comm_and_pcie.json
python3 benchmarks/phase1_mccl_bench.py -o results/phase1_mccl.json

echo "=== [6/9] Phase 2: Multi-Stream Overlap (PCIe DMA, MCCL, SM-Disjoint) ==="
python3 benchmarks/phase2_overlap.py -o results/phase2_overlap.json
python3 benchmarks/phase2b_sm_disjoint_overlap.py

echo "=== [7/9] Phase 3A: Deep Multi-Op MUSA Graph Cap Stress (2600 handles) ==="
python3 benchmarks/phase3_deep_graph_cap.py

echo "=== [8/9] Phase 4: Native mp_22 Fused Inference & Training Kernels ==="
python3 benchmarks/phase4_fused_kernel_audit.py -o results/phase4_fused_kernels.json
python3 benchmarks/phase4b_moe_int8_audit.py -o results/phase4b_moe_int8_train.json

echo "=== [9/9] Phase 5 & 6: musa_kvcacheio (5-GPU Duplex), VMM sleep_mode & MUSA 5.2 IPC ==="
python3 benchmarks/bench_kvcacheio.py -o results/phase5_kvcacheio.json
python3 benchmarks/bench_vmm_and_ipc.py -o results/phase6_vmm_and_ipc.json

echo "ALL VERIFICATION STAGES PASSED!"
