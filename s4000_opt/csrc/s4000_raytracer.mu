// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Monte Carlo Path Tracing Raytracer (ZERO RT cores).
// Pure MUSA C++ compute pipeline showcasing graphics/rendering throughput on MTT S4000:
//   - PCG32 per-pixel RNG + jittered anti-aliasing
//   - Physically-based materials: Lambertian diffuse, rough/mirror Metal, Fresnel Dielectric Glass, Emissive
//   - Up to 8 bounces with Russian Roulette path termination
//   - Exact hardware ray counter for true MRays/s measurement
//   - Row-tile sharding (y_start..y_end) for linear multi-GPU parallel rendering
//   - ACES filmic tone mapping + sRGB gamma 2.2 encoding
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 v3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
__device__ __forceinline__ float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ Vec3 norm3(Vec3 a) {
    float inv = rsqrtf(fmaxf(dot3(a, a), 1e-12f));
    return a * inv;
}

// Fast PCG32 RNG
__device__ __forceinline__ uint32_t pcg_next(uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float rand01(uint32_t& state) {
    return static_cast<float>(pcg_next(state)) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ Vec3 random_unit_vec(uint32_t& rng) {
    float z = 1.0f - 2.0f * rand01(rng);
    float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    float phi = 6.28318530718f * rand01(rng);
    return {r * cosf(phi), r * sinf(phi), z};
}

enum MatType : int {
    MAT_DIFFUSE = 0,
    MAT_METAL = 1,
    MAT_GLASS = 2,
    MAT_EMISSIVE = 3,
    MAT_CHECKER = 4,
};

struct Sphere {
    Vec3 center;
    float radius;
    Vec3 albedo;
    Vec3 emission;
    float param; // fuzz for metal, IOR for glass
    int mat;
};

constexpr int NUM_SPHERES = 18;

__device__ __constant__ Sphere kScene[NUM_SPHERES] = {
    // 0: Hero central dielectric glass sphere
    {{ 0.0f,  1.05f, -0.15f}, 1.05f, {0.98f, 0.99f, 1.00f}, {0.0f, 0.0f, 0.0f}, 1.50f, MAT_GLASS},
    // 1: Left polished gold metal sphere
    {{-2.25f, 1.00f, -0.65f}, 1.00f, {0.95f, 0.74f, 0.34f}, {0.0f, 0.0f, 0.0f}, 0.06f, MAT_METAL},
    // 2: Right mirror chrome sphere
    {{ 2.25f, 1.00f, -0.60f}, 1.00f, {0.92f, 0.94f, 0.98f}, {0.0f, 0.0f, 0.0f}, 0.02f, MAT_METAL},
    // 3: Back-left cobalt Lambertian sphere
    {{-1.35f, 0.75f, -2.55f}, 0.75f, {0.16f, 0.38f, 0.85f}, {0.0f, 0.0f, 0.0f}, 0.0f,  MAT_DIFFUSE},
    // 4: Back-right terracotta Lambertian sphere
    {{ 1.45f, 0.80f, -2.45f}, 0.80f, {0.86f, 0.28f, 0.20f}, {0.0f, 0.0f, 0.0f}, 0.0f,  MAT_DIFFUSE},
    // 5: Back-center emerald brushed metal
    {{ 0.05f, 1.30f, -3.50f}, 1.30f, {0.20f, 0.80f, 0.58f}, {0.0f, 0.0f, 0.0f}, 0.18f, MAT_METAL},
    // 6: Overhead warm studio softbox light
    {{-1.80f, 5.20f,  1.20f}, 1.35f, {1.00f, 1.00f, 1.00f}, {8.5f, 7.6f, 6.4f}, 0.0f,  MAT_EMISSIVE},
    // 7: Side cool cyan rim light
    {{ 4.50f, 3.60f, -1.50f}, 1.00f, {1.00f, 1.00f, 1.00f}, {3.2f, 5.8f, 9.5f}, 0.0f,  MAT_EMISSIVE},
    // 8..17: Foreground & midground jewel/matte accent spheres
    {{-1.05f, 0.38f,  1.25f}, 0.38f, {0.92f, 0.22f, 0.45f}, {0.0f, 0.0f, 0.0f}, 0.0f,  MAT_DIFFUSE},
    {{ 1.10f, 0.36f,  1.30f}, 0.36f, {0.96f, 0.98f, 1.00f}, {0.0f, 0.0f, 0.0f}, 1.52f, MAT_GLASS},
    {{ 0.15f, 0.30f,  1.70f}, 0.30f, {0.98f, 0.82f, 0.22f}, {0.0f, 0.0f, 0.0f}, 0.08f, MAT_METAL},
    {{-2.05f, 0.35f,  1.05f}, 0.35f, {0.22f, 0.85f, 0.92f}, {1.6f, 3.8f, 4.5f}, 0.0f,  MAT_EMISSIVE},
    {{ 2.15f, 0.35f,  1.00f}, 0.35f, {1.00f, 0.55f, 0.18f}, {4.5f, 2.2f, 0.8f}, 0.0f,  MAT_EMISSIVE},
    {{-3.30f, 0.55f, -1.80f}, 0.55f, {0.72f, 0.36f, 0.88f}, {0.0f, 0.0f, 0.0f}, 0.12f, MAT_METAL},
    {{ 3.35f, 0.55f, -1.75f}, 0.55f, {0.32f, 0.78f, 0.36f}, {0.0f, 0.0f, 0.0f}, 0.0f,  MAT_DIFFUSE},
    {{-0.75f, 0.26f,  2.10f}, 0.26f, {0.90f, 0.90f, 0.92f}, {0.0f, 0.0f, 0.0f}, 0.05f, MAT_METAL},
    {{ 0.85f, 0.25f,  2.15f}, 0.25f, {0.88f, 0.42f, 0.16f}, {0.0f, 0.0f, 0.0f}, 0.0f,  MAT_DIFFUSE},
    // 17: Giant ground sphere (y = 0 tangent plane)
    {{ 0.0f, -1000.0f, 0.0f}, 1000.0f, {0.80f, 0.80f, 0.82f}, {0.0f, 0.0f, 0.0f}, 0.0f, MAT_CHECKER},
};

__device__ __forceinline__ bool hit_scene(
    Vec3 ro, Vec3 rd, float& best_t, int& best_idx, Vec3& hit_p, Vec3& hit_n, bool& front_face)
{
    best_t = 1e20f;
    best_idx = -1;

#pragma unroll
    for (int i = 0; i < NUM_SPHERES; ++i) {
        Vec3 oc = ro - kScene[i].center;
        float r = kScene[i].radius;
        float b = dot3(oc, rd);
        float c = dot3(oc, oc) - r * r;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float s = sqrtf(disc);
            float t = -b - s;
            if (t < 1e-3f) t = -b + s;
            if (t > 1e-3f && t < best_t) {
                best_t = t;
                best_idx = i;
            }
        }
    }

    if (best_idx < 0) return false;
    hit_p = ro + rd * best_t;
    Vec3 outward_n = (hit_p - kScene[best_idx].center) * (1.0f / kScene[best_idx].radius);
    front_face = dot3(rd, outward_n) < 0.0f;
    hit_n = front_face ? outward_n : (outward_n * -1.0f);
    return true;
}

__device__ __forceinline__ float schlick(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    float x = 1.0f - cosine;
    return r0 + (1.0f - r0) * (x * x * x * x * x);
}

__device__ __forceinline__ Vec3 aces_tonemap(Vec3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    auto tm = [=](float v) {
        float num = v * (a * v + b);
        float den = v * (c * v + d) + e;
        return fminf(fmaxf(num / den, 0.0f), 1.0f);
    };
    return {tm(x.x), tm(x.y), tm(x.z)};
}

__global__ void pathtrace_tile_kernel(
    uint8_t* __restrict__ rgb_out,
    unsigned long long* __restrict__ ray_counter,
    int width,
    int height,
    int y_offset,
    int y_stride,
    int spp,
    int max_bounces)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int row_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int py = y_offset + row_idx * y_stride;
    if (px >= width || py >= height) return;

    // Camera setup (16:9 studio shot)
    Vec3 cam_pos = v3(0.0f, 1.95f, 5.20f);
    Vec3 look_at = v3(0.0f, 0.90f, -0.50f);
    Vec3 up      = v3(0.0f, 1.0f, 0.0f);
    Vec3 forward = norm3(look_at - cam_pos);
    Vec3 right   = norm3(cross3(forward, up));
    Vec3 cam_up  = cross3(right, forward);

    float aspect = static_cast<float>(width) / static_cast<float>(height);
    float half_h = tanf(38.0f * 0.5f * 3.14159265f / 180.0f);
    float half_w = aspect * half_h;

    uint32_t rng = static_cast<uint32_t>(py * width + px) * 9781u + 6271u;
    Vec3 accum = v3(0.0f, 0.0f, 0.0f);
    uint32_t local_rays = 0;

    for (int s = 0; s < spp; ++s) {
        float u = ((static_cast<float>(px) + rand01(rng)) / static_cast<float>(width)) * 2.0f - 1.0f;
        float v = 1.0f - ((static_cast<float>(py) + rand01(rng)) / static_cast<float>(height)) * 2.0f;

        Vec3 ro = cam_pos;
        Vec3 rd = norm3(forward + right * (u * half_w) + cam_up * (v * half_h));
        Vec3 throughput = v3(1.0f, 1.0f, 1.0f);

        for (int bounce = 0; bounce < max_bounces; ++bounce) {
            ++local_rays;
            float t;
            int idx;
            Vec3 hp, hn;
            bool front;

            if (!hit_scene(ro, rd, t, idx, hp, hn, front)) {
                // Studio twilight gradient sky dome
                float sky_t = 0.5f * (rd.y + 1.0f);
                Vec3 sky = v3(0.06f, 0.08f, 0.14f) * (1.0f - sky_t) + v3(0.28f, 0.36f, 0.52f) * sky_t;
                accum = accum + throughput * sky;
                break;
            }

            const Sphere& sp = kScene[idx];
            if (sp.mat == MAT_EMISSIVE) {
                accum = accum + throughput * sp.emission;
                break;
            }

            if (sp.mat == MAT_DIFFUSE || sp.mat == MAT_CHECKER) {
                Vec3 alb = sp.albedo;
                if (sp.mat == MAT_CHECKER) {
                    int cx = static_cast<int>(floorf(hp.x * 1.25f));
                    int cz = static_cast<int>(floorf(hp.z * 1.25f));
                    bool even = ((cx + cz) & 1) == 0;
                    alb = even ? v3(0.84f, 0.85f, 0.88f) : v3(0.14f, 0.16f, 0.20f);
                }
                throughput = throughput * alb;
                ro = hp + hn * 1e-3f;
                rd = norm3(hn + random_unit_vec(rng));
            } else if (sp.mat == MAT_METAL) {
                Vec3 refl = rd - hn * (2.0f * dot3(rd, hn));
                Vec3 scattered = norm3(refl + random_unit_vec(rng) * sp.param);
                if (dot3(scattered, hn) <= 0.0f) break;
                throughput = throughput * sp.albedo;
                ro = hp + hn * 1e-3f;
                rd = scattered;
            } else if (sp.mat == MAT_GLASS) {
                float etai_over_etat = front ? (1.0f / sp.param) : sp.param;
                float cos_theta = fminf(dot3(rd * -1.0f, hn), 1.0f);
                float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
                bool cannot_refract = etai_over_etat * sin_theta > 1.0f;
                Vec3 dir;
                if (cannot_refract || schlick(cos_theta, etai_over_etat) > rand01(rng)) {
                    dir = rd - hn * (2.0f * dot3(rd, hn));
                    ro = hp + hn * 1e-3f;
                } else {
                    Vec3 r_perp = (rd + hn * cos_theta) * etai_over_etat;
                    Vec3 r_para = hn * (-sqrtf(fabsf(1.0f - dot3(r_perp, r_perp))));
                    dir = norm3(r_perp + r_para);
                    ro = hp - hn * 1e-3f;
                }
                throughput = throughput * sp.albedo;
                rd = dir;
            }

            // Russian Roulette after 3 bounces
            if (bounce >= 3) {
                float p_survive = fminf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.95f);
                if (p_survive < 0.05f || rand01(rng) > p_survive) break;
                throughput = throughput * (1.0f / p_survive);
            }
        }
    }

    // Tone map + sRGB gamma 2.2
    Vec3 col = aces_tonemap(accum * (1.0f / static_cast<float>(spp)));
    col.x = powf(col.x, 1.0f / 2.2f);
    col.y = powf(col.y, 1.0f / 2.2f);
    col.z = powf(col.z, 1.0f / 2.2f);

    int64_t out_idx = (static_cast<int64_t>(row_idx) * width + px) * 3;
    rgb_out[out_idx + 0] = static_cast<uint8_t>(fminf(fmaxf(col.x * 255.0f + 0.5f, 0.0f), 255.0f));
    rgb_out[out_idx + 1] = static_cast<uint8_t>(fminf(fmaxf(col.y * 255.0f + 0.5f, 0.0f), 255.0f));
    rgb_out[out_idx + 2] = static_cast<uint8_t>(fminf(fmaxf(col.z * 255.0f + 0.5f, 0.0f), 255.0f));

    // Warp-reduced exact ray count update (1 atomicAdd per warp instead of 32!)
    uint32_t sum_r = local_rays;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_r += __shfl_down_sync(0xffffffffu, sum_r, offset);
    }
    if ((threadIdx.y * blockDim.x + threadIdx.x) % 32 == 0) {
        atomicAdd(ray_counter, static_cast<unsigned long long>(sum_r));
    }
}

} // namespace

extern "C" {

int s4000_pathtrace_tile(
    void* rgb_out,
    void* ray_counter,
    int width,
    int height,
    int y_offset,
    int y_stride,
    int spp,
    int max_bounces,
    void* stream)
{
    if (width <= 0 || height <= 0 || y_offset < 0 || y_stride <= 0 || y_offset >= height || spp <= 0) return -1;
    int num_rows = (height - 1 - y_offset) / y_stride + 1;
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (num_rows + 15) / 16);
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    pathtrace_tile_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<uint8_t*>(rgb_out),
        reinterpret_cast<unsigned long long*>(ray_counter),
        width, height, y_offset, y_stride, spp, max_bounces);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
