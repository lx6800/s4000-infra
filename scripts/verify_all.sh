#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/17] s4000-opt doctor & profile ==="
s4000-opt doctor -o results/doctor_8x_s4000.json
s4000-opt profile --device musa:0 --tokens 128 --hidden-size 5120 -o results/profile_mlp_128.json

echo "=== [2/17] Phase 1A: Roofline (GDDR6 / GEMM / M-sweep) ==="
python3 benchmarks/phase1_roofline.py --device musa:0 -o results/phase1_roofline.json

echo "=== [3/17] Phase 1B: L2 Graph-Batched, INT8 Roofline & Exhaustive 65536 Audit ==="
python3 benchmarks/phase1_l2_and_int8.py -o results/phase1_l2_int8_exhaustive.json

echo "=== [4/17] Phase 1C: Eager-vs-Graph Launch Cliff & Graph Handle Limit ==="
python3 benchmarks/phase1_launch_and_graph.py --device musa:0 --max-graphs 2400 --step 200 -o results/phase1_launch_and_graph.json

echo "=== [5/17] Phase 1D: 8x8 P2P, PCIe Gen5 DMA & 2/4/8-GPU MCCL ==="
python3 benchmarks/phase1_comm_and_pcie.py -o results/phase1_comm_and_pcie.json
python3 benchmarks/phase1_mccl_bench.py -o results/phase1_mccl.json

echo "=== [6/17] Phase 2: Multi-Stream Overlap (PCIe DMA, MCCL, SM-Disjoint) ==="
python3 benchmarks/phase2_overlap.py -o results/phase2_overlap.json
python3 benchmarks/phase2b_sm_disjoint_overlap.py

echo "=== [7/17] Phase 3A: Deep Multi-Op MUSA Graph Cap Stress (2600 handles) ==="
python3 benchmarks/phase3_deep_graph_cap.py

echo "=== [8/17] Phase 4: Native mp_22 Fused Inference & Training Kernels ==="
python3 benchmarks/phase4_fused_kernel_audit.py -o results/phase4_fused_kernels.json
python3 benchmarks/phase4b_moe_int8_audit.py -o results/phase4b_moe_int8_train.json
python3 benchmarks/phase6b_vision_rope_3d.py -o results/phase6b_vision_rope_3d.json

echo "=== [9/17] Phase 5A: musa_kvcacheio (5-GPU Duplex & Page Sweep) ==="
python3 benchmarks/bench_kvcacheio.py -o results/phase5_kvcacheio.json

echo "=== [10/17] Phase 5C: Custom mp_22 P2P AllReduce vs MCCL (2/4/8 GPUs) ==="
python3 benchmarks/phase5c_p2p_car_vs_mccl.py -o results/phase5c_p2p_car_vs_mccl.json

echo "=== [11/17] Phase 6: Native MUSA VMM sleep_mode & MUSA 5.2 IPC Sub-Slice Audit ==="
python3 benchmarks/bench_vmm_and_ipc.py -o results/phase6_vmm_and_ipc.json

echo "=== [12/17] Phase 7A: Native mp_22 W4A16 (group-128) & W8A16 Decode GEMV ==="
python3 benchmarks/phase7a_w4a16_w8a16_gemv.py

echo "=== [13/17] Phase 7B: Native mp_22 Paged INT8 KV + GQA-Fused Split-K 128K Attention ==="
python3 benchmarks/phase7b_int8_kv_128k.py

echo "=== [14/17] Phase 7C: Native mp_22 Fused Speculative / MTP Verification Kernels ==="
python3 benchmarks/phase7c_spec_verify_kernel.py

echo "=== [15/17] Phase 7D: Native mp_22 INT8 Video-DiT Engine (Wan2.2 AdaLN+Q8 / 3D RoPE) ==="
python3 benchmarks/phase7d_dit_int8.py

echo "=== [16/17] Phase 7E: Native mp_22 Monte Carlo Path Tracing Raytracer (Multi-GPU) ==="
python3 benchmarks/phase7e_raytracer.py

echo "=== [17/17] Phase 7F: Multi-Process Hardened s4000_commx IPC AllReduce & Guard Audit ==="
python3 benchmarks/phase7f_commx_multiproc.py

echo "ALL 17 VERIFICATION STAGES PASSED!"
