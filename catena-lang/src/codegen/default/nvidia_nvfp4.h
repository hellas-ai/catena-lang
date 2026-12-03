// CATENA_CUDA_ARCH=sm_120a
#include <cuda_fp4.h>
#include <cuda_fp8.h>

struct catena_nvfp4_e2m1x8_t { uint32_t bits; };
struct catena_nvfp4_ue4m3x4_t { uint32_t bits; };
struct catena_nvfp4_group16_t { uint32_t low, high, scale; };
struct catena_mma_nvfp4_a_t { uint32_t reg[4], scale; };
struct catena_mma_nvfp4_b_t { uint32_t reg[2], scale; };

__device__ inline uint32_t catena_nvfp4_pack_scales(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return (a & 255) | ((b & 255) << 8) | ((c & 255) << 16) | ((d & 255) << 24);
}

template<class... Values>
__device__ inline catena_nvfp4_group16_t catena_nvfp4_quantize16(float outer_scale, Values... values) {
    static_assert(sizeof...(values) == 16);
    const float x[16] = {static_cast<float>(values)...};
    float amax = 0.0f;
    #pragma unroll
    for (float v : x) amax = fmaxf(amax, fabsf(v));
    const __nv_fp8_e4m3 encoded((amax / outer_scale) / 6.0f);
    const float scale = static_cast<float>(encoded) * outer_scale;
    const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
    uint32_t packed[2]{};
    #pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const auto fp4 = __nv_fp4x2_e2m1(make_float2(x[2 * pair] * inverse, x[2 * pair + 1] * inverse));
        packed[pair / 4] |= uint32_t(fp4.__x) << (8 * (pair % 4));
    }
    return {packed[0], packed[1], uint32_t(encoded.__x)};
}

__device__ inline catena_mma_nvfp4_a_t catena_mma_nvfp4_a_pack(
    catena_nvfp4_e2m1x8_t a0, catena_nvfp4_e2m1x8_t a1,
    catena_nvfp4_e2m1x8_t a2, catena_nvfp4_e2m1x8_t a3, catena_nvfp4_ue4m3x4_t s) {
    return {{a0.bits, a1.bits, a2.bits, a3.bits}, s.bits};
}

__device__ inline catena_mma_nvfp4_b_t catena_mma_nvfp4_b_pack(
    catena_nvfp4_e2m1x8_t b0, catena_nvfp4_e2m1x8_t b1, catena_nvfp4_ue4m3x4_t s) {
    return {{b0.bits, b1.bits}, s.bits};
}

// All lanes participate. Each scale word contains four K-contiguous scales.
__device__ inline catena_mma_f32_acc_t catena_mma_nvfp4_f32(
    catena_mma_nvfp4_a_t a, catena_mma_nvfp4_b_t b, catena_mma_f32_acc_t c) {
    catena_mma_f32_acc_t d{};
    constexpr uint16_t selector = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "{%14}, {%15,%16}, {%17}, {%18,%19};"
        : "=f"(d.elt[0]), "=f"(d.elt[1]), "=f"(d.elt[2]), "=f"(d.elt[3])
        : "r"(a.reg[0]), "r"(a.reg[1]), "r"(a.reg[2]), "r"(a.reg[3]),
          "r"(b.reg[0]), "r"(b.reg[1]),
          "f"(c.elt[0]), "f"(c.elt[1]), "f"(c.elt[2]), "f"(c.elt[3]),
          "r"(a.scale), "h"(selector), "h"(selector),
          "r"(b.scale), "h"(selector), "h"(selector));
    return d;
}
