// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Scientific Computing / HPC Suite:
//   1. 2.5D Register-Pipelined + Shared-Memory Tiled 3D 7-Point Heat/Wave PDE Stencil
//      (CFD, meteorology, seismic wave modeling -> saturates GDDR6 bandwidth!).
//   2. Shared-Memory Tiled All-Pairs N-Body Gravitational / Molecular Dynamics Force Kernel
//      (20 FLOPs/interaction -> pushes toward S4000's 16.14 TFLOPS FP32 hardware ceiling!).
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int ST_BX = 32;
constexpr int ST_BY = 8;
constexpr int NB_TILE = 128;

// ============================================================================
// Kernel 1: 2.5D Shared-Memory + Z-Register-Pipelined 3D 7-Point PDE Stencil
//   out[z, y, x] = c0 * in[z, y, x] + c1 * (
//       in[z, y, x-1] + in[z, y, x+1] +
//       in[z, y-1, x] + in[z, y+1, x] +
//       in[z-1, y, x] + in[z+1, y, x])
//
// Each 32x8 block sweeps along Z holding (z_prev, z_curr, z_next) in registers and
// caching the XY tile + 1-cell halo in shared memory -> reads each cell from GDDR6 ONCE!
// ============================================================================
__global__ void stencil_3d_7pt_25d_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    int nx,
    int ny,
    int nz,
    float c0,
    float c1)
{
    int x = blockIdx.x * ST_BX + threadIdx.x;
    int y = blockIdx.y * ST_BY + threadIdx.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;
    int stride_y = nx;
    int stride_z = nx * ny;

    __shared__ float smem[ST_BY + 2][ST_BX + 2];

    bool in_xy = (x < nx && y < ny);
    bool interior_xy = (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1);

    int64_t xy_off = static_cast<int64_t>(y) * stride_y + x;
    float z_prev = in_xy ? in[xy_off] : 0.0f;
    float z_curr = (in_xy && nz > 1) ? in[xy_off + stride_z] : 0.0f;

    for (int z = 1; z < nz - 1; ++z) {
        int64_t cur_idx = xy_off + static_cast<int64_t>(z) * stride_z;
        float z_next = in_xy ? in[cur_idx + stride_z] : 0.0f;

        smem[ty][tx] = z_curr;
        if (threadIdx.x == 0) {
            smem[ty][0] = (x > 0 && y < ny) ? in[cur_idx - 1] : 0.0f;
        }
        if (threadIdx.x == ST_BX - 1 || x == nx - 1) {
            smem[ty][tx + 1] = (x + 1 < nx && y < ny) ? in[cur_idx + 1] : 0.0f;
        }
        if (threadIdx.y == 0) {
            smem[0][tx] = (y > 0 && x < nx) ? in[cur_idx - stride_y] : 0.0f;
        }
        if (threadIdx.y == ST_BY - 1 || y == ny - 1) {
            smem[ty + 1][tx] = (y + 1 < ny && x < nx) ? in[cur_idx + stride_y] : 0.0f;
        }
        __syncthreads();

        if (interior_xy) {
            float neighbors = smem[ty][tx - 1] + smem[ty][tx + 1]
                            + smem[ty - 1][tx] + smem[ty + 1][tx]
                            + z_prev + z_next;
            out[cur_idx] = fmaf(c1, neighbors, c0 * z_curr);
        }
        __syncthreads();

        z_prev = z_curr;
        z_curr = z_next;
    }
}

// ============================================================================
// Kernel 2: Shared-Memory Tiled All-Pairs N-Body Force Calculation (FP32, 128-thread max occupancy)
//   pos_mass: [N, 4] float4 (x, y, z, mass)
//   acc_out:  [N, 3] float3 (ax, ay, az)
//   20 FLOPs per pair interaction (standard NVIDIA CUDA N-Body TFLOPS convention).
// ============================================================================
__global__ void nbody_tiled_fp32_kernel(
    float* __restrict__ acc_out,
    const float4* __restrict__ pos_mass,
    int N,
    float softening2)
{
    int i = blockIdx.x * NB_TILE + threadIdx.x;
    int tid = threadIdx.x;

    float4 pi = (i < N) ? pos_mass[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ax = 0.0f, ay = 0.0f, az = 0.0f;

    __shared__ float4 smem_p[NB_TILE];
    int num_tiles = (N + NB_TILE - 1) / NB_TILE;

    for (int tile = 0; tile < num_tiles; ++tile) {
        int j_glob = tile * NB_TILE + tid;
        smem_p[tid] = (j_glob < N) ? pos_mass[j_glob] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        __syncthreads();

        if (i < N) {
#pragma unroll 8
            for (int j = 0; j < NB_TILE; ++j) {
                float4 pj = smem_p[j];
                float dx = pj.x - pi.x;
                float dy = pj.y - pi.y;
                float dz = pj.z - pi.z;
                float dist2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, softening2)));
                float inv_d = rsqrtf(dist2);
                float inv_d3 = inv_d * inv_d * inv_d;
                float s = pj.w * inv_d3;
                ax = fmaf(dx, s, ax);
                ay = fmaf(dy, s, ay);
                az = fmaf(dz, s, az);
            }
        }
        __syncthreads();
    }

    if (i < N) {
        acc_out[i * 3 + 0] = ax;
        acc_out[i * 3 + 1] = ay;
        acc_out[i * 3 + 2] = az;
    }
}

} // namespace

extern "C" {

int s4000_stencil_3d_7pt(
    void* out, const void* in, int nx, int ny, int nz, float c0, float c1, void* stream)
{
    if (nx < 3 || ny < 3 || nz < 3) return -1;
    dim3 block(ST_BX, ST_BY);
    dim3 grid((nx + ST_BX - 1) / ST_BX, (ny + ST_BY - 1) / ST_BY);
    stencil_3d_7pt_25d_kernel<<<grid, block, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<float*>(out), reinterpret_cast<const float*>(in), nx, ny, nz, c0, c1);
    return static_cast<int>(musaGetLastError());
}

int s4000_nbody_tiled_fp32(
    void* acc_out, const void* pos_mass, int N, float softening2, void* stream)
{
    if (N <= 0) return -1;
    int blocks = (N + NB_TILE - 1) / NB_TILE;
    nbody_tiled_fp32_kernel<<<blocks, NB_TILE, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<float*>(acc_out), reinterpret_cast<const float4*>(pos_mass), N, softening2);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
