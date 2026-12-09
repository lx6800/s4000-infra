// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Tile-Based 3D Gaussian Splatting (3DGS) Rasterizer.
// Pure MUSA C++ Kerbl et al. (SIGGRAPH 2023) EWA Splatting pipeline with ZERO CUDA dependencies:
//   1. gs_project_kernel: 3D quaternion/scale -> 3D covariance -> EWA Jacobian 2D covariance ->
//      inverse conic + 3-sigma bounding radius + tile touch counts.
//   2. gs_emit_tile_pairs_kernel: emits 64-bit (tile_id << 32 | depth_bits) sort keys + indices.
//   3. gs_find_tile_ranges_kernel: locates exact [start, end) range per 16x16 screen tile.
//   4. gs_render_tiles_kernel: 16x16 shared-memory batched front-to-back alpha compositing
//      with early transmittance termination (T < 1e-4).
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int TILE_W = 16;
constexpr int TILE_H = 16;
constexpr int TILE_THREADS = TILE_W * TILE_H; // 256

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    // For positive depths (z > 0), IEEE-754 bit order matches ascending float order!
    return u;
}

// ============================================================================
// Kernel 1: 3D -> 2D EWA Gaussian Projection & Conic Inverse
//   means3d:   [N, 3] float32
//   scales3d:  [N, 3] float32 (already positive)
//   quats:     [N, 4] float32 (w, x, y, z unit quaternion)
//   view_mat:  [16] float32 (row-major 4x4 world->camera; camera looks down +Z)
// ============================================================================
__global__ void gs_project_kernel(
    float* __restrict__ means2d,       // [N, 2]
    float* __restrict__ conics,        // [N, 3] (a, b, c of inv(cov2d))
    float* __restrict__ depths,        // [N]
    int32_t* __restrict__ radii,       // [N] (0 = culled)
    int32_t* __restrict__ tiles_touch, // [N]
    const float* __restrict__ means3d,
    const float* __restrict__ scales3d,
    const float* __restrict__ quats,
    const float* __restrict__ view_mat,
    int N,
    int W,
    int H,
    float fx,
    float fy,
    float cx,
    float cy,
    int grid_x,
    int grid_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float px = means3d[i * 3 + 0];
    float py = means3d[i * 3 + 1];
    float pz = means3d[i * 3 + 2];

    // Transform world -> camera
    float tx = view_mat[0] * px + view_mat[1] * py + view_mat[2]  * pz + view_mat[3];
    float ty = view_mat[4] * px + view_mat[5] * py + view_mat[6]  * pz + view_mat[7];
    float tz = view_mat[8] * px + view_mat[9] * py + view_mat[10] * pz + view_mat[11];

    if (tz <= 0.25f) {
        radii[i] = 0;
        tiles_touch[i] = 0;
        return;
    }

    float inv_z = 1.0f / tz;
    float u = fx * tx * inv_z + cx;
    float v = fy * ty * inv_z + cy;

    // Build 3x3 rotation matrix R from unit quaternion (w, x, y, z)
    float qw = quats[i * 4 + 0];
    float qx = quats[i * 4 + 1];
    float qy = quats[i * 4 + 2];
    float qz = quats[i * 4 + 3];
    float qnorm = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12f));
    qw *= qnorm; qx *= qnorm; qy *= qnorm; qz *= qnorm;

    float sx = scales3d[i * 3 + 0];
    float sy = scales3d[i * 3 + 1];
    float sz = scales3d[i * 3 + 2];

    // M = R * S
    float m00 = (1.0f - 2.0f * (qy * qy + qz * qz)) * sx;
    float m01 = (2.0f * (qx * qy - qw * qz)) * sy;
    float m02 = (2.0f * (qx * qz + qw * qy)) * sz;

    float m10 = (2.0f * (qx * qy + qw * qz)) * sx;
    float m11 = (1.0f - 2.0f * (qx * qx + qz * qz)) * sy;
    float m12 = (2.0f * (qy * qz - qw * qx)) * sz;

    float m20 = (2.0f * (qx * qz - qw * qy)) * sx;
    float m21 = (2.0f * (qy * qz + qw * qx)) * sy;
    float m22 = (1.0f - 2.0f * (qx * qx + qy * qy)) * sz;

    // 3D covariance Sigma = M * M^T (symmetric 6 values)
    float s00 = m00 * m00 + m01 * m01 + m02 * m02;
    float s01 = m00 * m10 + m01 * m11 + m02 * m12;
    float s02 = m00 * m20 + m01 * m21 + m02 * m22;
    float s11 = m10 * m10 + m11 * m11 + m12 * m12;
    float s12 = m10 * m20 + m11 * m21 + m12 * m22;
    float s22 = m20 * m20 + m21 * m21 + m22 * m22;

    // EWA projection Jacobian J (2x3) * W (3x3 view rotation)
    float limx = 1.3f * (cx / fx);
    float limy = 1.3f * (cy / fy);
    float x_cl = fminf(limx, fmaxf(-limx, tx * inv_z)) * tz;
    float y_cl = fminf(limy, fmaxf(-limy, ty * inv_z)) * tz;
    float inv_z2 = inv_z * inv_z;

    float j00 = fx * inv_z, j02 = -fx * x_cl * inv_z2;
    float j11 = fy * inv_z, j12 = -fy * y_cl * inv_z2;

    // T = J * W (2x3)
    float t00 = j00 * view_mat[0] + j02 * view_mat[8];
    float t01 = j00 * view_mat[1] + j02 * view_mat[9];
    float t02 = j00 * view_mat[2] + j02 * view_mat[10];
    float t10 = j11 * view_mat[4] + j12 * view_mat[8];
    float t11 = j11 * view_mat[5] + j12 * view_mat[9];
    float t12 = j11 * view_mat[6] + j12 * view_mat[10];

    // cov2d = T * Sigma * T^T + 0.3 * I (low-pass anti-aliasing filter)
    float a0 = t00 * s00 + t01 * s01 + t02 * s02;
    float a1 = t00 * s01 + t01 * s11 + t02 * s12;
    float a2 = t00 * s02 + t01 * s12 + t02 * s22;

    float b0 = t10 * s00 + t11 * s01 + t12 * s02;
    float b1 = t10 * s01 + t11 * s11 + t12 * s12;
    float b2 = t10 * s02 + t11 * s12 + t12 * s22;

    float cov_xx = a0 * t00 + a1 * t01 + a2 * t02 + 0.3f;
    float cov_xy = a0 * t10 + a1 * t11 + a2 * t12;
    float cov_yy = b0 * t10 + b1 * t11 + b2 * t12 + 0.3f;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (det <= 1e-6f) {
        radii[i] = 0;
        tiles_touch[i] = 0;
        return;
    }

    float inv_det = 1.0f / det;
    float conic_x =  cov_yy * inv_det;
    float conic_y = -cov_xy * inv_det;
    float conic_z =  cov_xx * inv_det;

    // 3-sigma screen radius from max eigenvalue
    float mid = 0.5f * (cov_xx + cov_yy);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float lambda_max = mid + disc;
    int radius = static_cast<int>(ceilf(3.0f * sqrtf(lambda_max)));
    if (radius <= 0 || radius > 128) {
        if (radius > 128) radius = 128;
        else {
            radii[i] = 0;
            tiles_touch[i] = 0;
            return;
        }
    }

    int tx_min = max(0, min(grid_x, static_cast<int>((u - radius) / TILE_W)));
    int tx_max = max(0, min(grid_x, static_cast<int>((u + radius + TILE_W - 1) / TILE_W)));
    int ty_min = max(0, min(grid_y, static_cast<int>((v - radius) / TILE_H)));
    int ty_max = max(0, min(grid_y, static_cast<int>((v + radius + TILE_H - 1) / TILE_H)));
    int nt = (tx_max - tx_min) * (ty_max - ty_min);
    if (nt <= 0) {
        radii[i] = 0;
        tiles_touch[i] = 0;
        return;
    }

    means2d[i * 2 + 0] = u;
    means2d[i * 2 + 1] = v;
    conics[i * 3 + 0]  = conic_x;
    conics[i * 3 + 1]  = conic_y;
    conics[i * 3 + 2]  = conic_z;
    depths[i]          = tz;
    radii[i]           = radius;
    tiles_touch[i]     = nt;
}

// ============================================================================
// Kernel 2: Emit (tile_id << 32 | depth_u32) sort keys and Gaussian indices
// ============================================================================
__global__ void gs_emit_tile_pairs_kernel(
    int64_t* __restrict__ keys_out,
    int32_t* __restrict__ vals_out,
    const float* __restrict__ means2d,
    const float* __restrict__ depths,
    const int32_t* __restrict__ radii,
    const int64_t* __restrict__ offsets, // inclusive prefix sum of tiles_touch
    int N,
    int grid_x,
    int grid_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int r = radii[i];
    if (r <= 0) return;

    float u = means2d[i * 2 + 0];
    float v = means2d[i * 2 + 1];
    uint32_t depth_bits = float_to_sortable_u32(depths[i]);

    int tx_min = max(0, min(grid_x, static_cast<int>((u - r) / TILE_W)));
    int tx_max = max(0, min(grid_x, static_cast<int>((u + r + TILE_W - 1) / TILE_W)));
    int ty_min = max(0, min(grid_y, static_cast<int>((v - r) / TILE_H)));
    int ty_max = max(0, min(grid_y, static_cast<int>((v + r + TILE_H - 1) / TILE_H)));

    int64_t pos = (i == 0) ? 0 : offsets[i - 1];
    for (int ty = ty_min; ty < ty_max; ++ty) {
        for (int tx = tx_min; tx < tx_max; ++tx) {
            uint64_t tile_id = static_cast<uint64_t>(ty * grid_x + tx);
            uint64_t key = (tile_id << 32) | static_cast<uint64_t>(depth_bits);
            keys_out[pos] = static_cast<int64_t>(key);
            vals_out[pos] = i;
            ++pos;
        }
    }
}

// ============================================================================
// Kernel 3: Identify [start, end) index range per tile from sorted keys
// ============================================================================
__global__ void gs_find_tile_ranges_kernel(
    int32_t* __restrict__ tile_ranges, // [num_tiles, 2] initialized to 0
    const int64_t* __restrict__ sorted_keys,
    int64_t num_pairs)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    uint32_t cur_tile = static_cast<uint32_t>(static_cast<uint64_t>(sorted_keys[idx]) >> 32);
    if (idx == 0) {
        tile_ranges[cur_tile * 2 + 0] = 0;
    } else {
        uint32_t prev_tile = static_cast<uint32_t>(static_cast<uint64_t>(sorted_keys[idx - 1]) >> 32);
        if (cur_tile != prev_tile) {
            tile_ranges[prev_tile * 2 + 1] = static_cast<int32_t>(idx);
            tile_ranges[cur_tile * 2 + 0]  = static_cast<int32_t>(idx);
        }
    }
    if (idx == num_pairs - 1) {
        tile_ranges[cur_tile * 2 + 1] = static_cast<int32_t>(num_pairs);
    }
}

// ============================================================================
// Kernel 4: 16x16 Shared-Memory Batched Front-to-Back 3DGS Alpha Compositing
// ============================================================================
__global__ void gs_render_tiles_kernel(
    uint8_t* __restrict__ rgb_out,     // [H, W, 3] uint8
    const int32_t* __restrict__ tile_ranges,
    const int32_t* __restrict__ sorted_vals,
    const float* __restrict__ means2d,
    const float* __restrict__ conics,
    const float* __restrict__ colors,  // [N, 3] float32 in [0, 1]
    const float* __restrict__ opacities, // [N] float32 in [0, 1]
    int W,
    int H,
    int grid_x)
{
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int px = tx * TILE_W + threadIdx.x;
    int py = ty * TILE_H + threadIdx.y;
    int tid = threadIdx.y * TILE_W + threadIdx.x;
    bool inside = (px < W && py < H);

    int tile_id = ty * grid_x + tx;
    int start = tile_ranges[tile_id * 2 + 0];
    int end   = tile_ranges[tile_id * 2 + 1];

    float xf = static_cast<float>(px) + 0.5f;
    float yf = static_cast<float>(py) + 0.5f;

    float T = 1.0f;
    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    bool done = !inside;

    __shared__ float sm_u[TILE_THREADS];
    __shared__ float sm_v[TILE_THREADS];
    __shared__ float sm_cx[TILE_THREADS];
    __shared__ float sm_cy[TILE_THREADS];
    __shared__ float sm_cz[TILE_THREADS];
    __shared__ float sm_r[TILE_THREADS];
    __shared__ float sm_g[TILE_THREADS];
    __shared__ float sm_b[TILE_THREADS];
    __shared__ float sm_op[TILE_THREADS];
    __shared__ int sm_done_count;

    int total = end - start;
    int num_batches = (total + TILE_THREADS - 1) / TILE_THREADS;

    for (int b = 0; b < num_batches; ++b) {
        if (tid == 0) sm_done_count = 0;
        __syncthreads();
        if (done) atomicAdd(&sm_done_count, 1);
        __syncthreads();
        if (sm_done_count == TILE_THREADS) break;

        int batch_base = start + b * TILE_THREADS;
        int idx = batch_base + tid;
        int valid_in_batch = min(TILE_THREADS, end - batch_base);
        if (tid < valid_in_batch) {
            int gid = sorted_vals[idx];
            sm_u[tid]  = means2d[gid * 2 + 0];
            sm_v[tid]  = means2d[gid * 2 + 1];
            sm_cx[tid] = conics[gid * 3 + 0];
            sm_cy[tid] = conics[gid * 3 + 1];
            sm_cz[tid] = conics[gid * 3 + 2];
            sm_r[tid]  = colors[gid * 3 + 0];
            sm_g[tid]  = colors[gid * 3 + 1];
            sm_b[tid]  = colors[gid * 3 + 2];
            sm_op[tid] = opacities[gid];
        }
        __syncthreads();

        if (!done) {
            for (int j = 0; j < valid_in_batch; ++j) {
                float dx = xf - sm_u[j];
                float dy = yf - sm_v[j];
                float power = -0.5f * (sm_cx[j] * dx * dx + sm_cz[j] * dy * dy) - sm_cy[j] * dx * dy;
                if (power > 0.0f) continue;
                float alpha = fminf(0.99f, sm_op[j] * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;
                float test_T = T * (1.0f - alpha);
                if (test_T < 1e-4f) {
                    done = true;
                    break;
                }
                float w = alpha * T;
                cr = fmaf(w, sm_r[j], cr);
                cg = fmaf(w, sm_g[j], cg);
                cb = fmaf(w, sm_b[j], cb);
                T = test_T;
            }
        }
        __syncthreads();
    }

    if (inside) {
        // Deep space midnight background blend
        float bg_t = static_cast<float>(py) / static_cast<float>(H);
        float bg_r = 0.015f + 0.025f * bg_t;
        float bg_g = 0.020f + 0.035f * bg_t;
        float bg_b = 0.055f + 0.065f * bg_t;

        float out_r = fminf(fmaxf(cr + T * bg_r, 0.0f), 1.0f);
        float out_g = fminf(fmaxf(cg + T * bg_g, 0.0f), 1.0f);
        float out_b = fminf(fmaxf(cb + T * bg_b, 0.0f), 1.0f);

        int64_t oidx = (static_cast<int64_t>(py) * W + px) * 3;
        rgb_out[oidx + 0] = static_cast<uint8_t>(out_r * 255.0f + 0.5f);
        rgb_out[oidx + 1] = static_cast<uint8_t>(out_g * 255.0f + 0.5f);
        rgb_out[oidx + 2] = static_cast<uint8_t>(out_b * 255.0f + 0.5f);
    }
}

} // namespace

extern "C" {

int s4000_gs_project(
    void* means2d, void* conics, void* depths, void* radii, void* tiles_touch,
    const void* means3d, const void* scales3d, const void* quats, const void* view_mat,
    int N, int W, int H, float fx, float fy, float cx, float cy, int grid_x, int grid_y, void* stream)
{
    int blocks = (N + 255) / 256;
    gs_project_kernel<<<blocks, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<float*>(means2d), reinterpret_cast<float*>(conics),
        reinterpret_cast<float*>(depths), reinterpret_cast<int32_t*>(radii),
        reinterpret_cast<int32_t*>(tiles_touch),
        reinterpret_cast<const float*>(means3d), reinterpret_cast<const float*>(scales3d),
        reinterpret_cast<const float*>(quats), reinterpret_cast<const float*>(view_mat),
        N, W, H, fx, fy, cx, cy, grid_x, grid_y);
    return static_cast<int>(musaGetLastError());
}

int s4000_gs_emit_tile_pairs(
    void* keys_out, void* vals_out,
    const void* means2d, const void* depths, const void* radii, const void* offsets,
    int N, int grid_x, int grid_y, void* stream)
{
    int blocks = (N + 255) / 256;
    gs_emit_tile_pairs_kernel<<<blocks, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<int64_t*>(keys_out), reinterpret_cast<int32_t*>(vals_out),
        reinterpret_cast<const float*>(means2d), reinterpret_cast<const float*>(depths),
        reinterpret_cast<const int32_t*>(radii), reinterpret_cast<const int64_t*>(offsets),
        N, grid_x, grid_y);
    return static_cast<int>(musaGetLastError());
}

int s4000_gs_find_tile_ranges(void* tile_ranges, const void* sorted_keys, int64_t num_pairs, void* stream)
{
    if (num_pairs <= 0) return 0;
    int blocks = static_cast<int>((num_pairs + 255) / 256);
    gs_find_tile_ranges_kernel<<<blocks, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<int32_t*>(tile_ranges),
        reinterpret_cast<const int64_t*>(sorted_keys), num_pairs);
    return static_cast<int>(musaGetLastError());
}

int s4000_gs_render_tiles(
    void* rgb_out, const void* tile_ranges, const void* sorted_vals,
    const void* means2d, const void* conics, const void* colors, const void* opacities,
    int W, int H, int grid_x, int grid_y, void* stream)
{
    dim3 grid(grid_x, grid_y);
    dim3 block(TILE_W, TILE_H);
    gs_render_tiles_kernel<<<grid, block, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<uint8_t*>(rgb_out),
        reinterpret_cast<const int32_t*>(tile_ranges),
        reinterpret_cast<const int32_t*>(sorted_vals),
        reinterpret_cast<const float*>(means2d),
        reinterpret_cast<const float*>(conics),
        reinterpret_cast<const float*>(colors),
        reinterpret_cast<const float*>(opacities),
        W, H, grid_x);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
