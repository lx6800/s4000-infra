
#include <musa_runtime.h>
#include <stdint.h>

// Heavy FMA compute-bound kernel with explicit CTA count (1 CTA per target MP)
__global__ void bounded_mp_fma_kernel(float* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0001f + (tid & 255) * 1e-4f;
    float b = 0.9999f;
    float c = 0.0001f;
    float d = 1.0002f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        d = fmaf(d, a, b);
        c = fmaf(c, d, a);
        b = fmaf(b, c, d);
    }
    if (tid < 65536) {
        out[tid] = a + b + c + d;
    }
}

extern "C" int s4000_launch_bounded_mp_compute(void* out, int num_blocks, int iters, void* stream) {
    bounded_mp_fma_kernel<<<num_blocks, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<float*>(out), iters
    );
    return static_cast<int>(musaGetLastError());
}
