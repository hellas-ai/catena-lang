// CATENA_CUDA_MIN_SM=89: native E4M3 tensor-core module.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#error "NVIDIA E4M3 MMA requires sm_89 or later"
#endif
struct catena_mma_fp8_a_t { uint32_t word[4]; };
struct catena_mma_fp8_b_t { uint32_t word[2]; };
__device__ inline catena_mma_fp8_a_t catena_mma_fp8_a_pack(catena_fp8_e4m3x4_t a, catena_fp8_e4m3x4_t b, catena_fp8_e4m3x4_t c, catena_fp8_e4m3x4_t d) { return {{a.bits,b.bits,c.bits,d.bits}}; }
__device__ inline catena_mma_fp8_b_t catena_mma_fp8_b_pack(catena_fp8_e4m3x4_t a, catena_fp8_e4m3x4_t b) { return {{a.bits,b.bits}}; }
__device__ inline catena_mma_f32_acc_t catena_mma_fp8_native(catena_mma_fp8_a_t a, catena_mma_fp8_b_t b, catena_mma_f32_acc_t c) {
    catena_mma_f32_acc_t d{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d.elt[0]), "=f"(d.elt[1]), "=f"(d.elt[2]), "=f"(d.elt[3])
        : "r"(a.word[0]), "r"(a.word[1]), "r"(a.word[2]), "r"(a.word[3]),
          "r"(b.word[0]), "r"(b.word[1]),
          "f"(c.elt[0]), "f"(c.elt[1]), "f"(c.elt[2]), "f"(c.elt[3]));
#else
    catena_assert(false); // HIP has no native NVIDIA MMA; enable emulation.
#endif
    return d;
}
