// Preserve PTX register/lane layout on CUDA and on width-32 HIP subgroups.
// A complete, converged group of 32 lanes must execute every shuffle.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CATENA_MMA_FP8_NOINLINE __noinline__
#else
#define CATENA_MMA_FP8_NOINLINE __attribute__((noinline))
#endif
template<int Mode>
__device__ CATENA_MMA_FP8_NOINLINE catena_mma_f32_acc_t catena_mma_fp8_simulate(
    catena_mma_fp8_a_t a, catena_mma_fp8_b_t b, catena_mma_f32_acc_t c) {
    static_assert(Mode == 1 || Mode == 2, "MMA simulation profile must be selected at compile time");
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const unsigned linear = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned lane = linear & 31u, group = lane / 4, thread = lane % 4;
    uint8_t av[2][32], bv[2][32];
    #pragma unroll
    for (unsigned pair = 0; pair < 8; ++pair) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const uint32_t own_a = a.word[2*(pair/4)+i], own_b = b.word[pair/4];
            const unsigned source_a = group*4 + pair%4;
            const unsigned source_b = (2*thread+i)*4 + pair%4;
#if defined(__CUDA_ARCH__)
            const uint32_t ap = __shfl_sync(0xffffffffu,own_a,source_a,32);
            const uint32_t bp = __shfl_sync(0xffffffffu,own_b,source_b,32);
#else
            const uint32_t ap = __shfl(own_a,source_a,32);
            const uint32_t bp = __shfl(own_b,source_b,32);
#endif
            #pragma unroll
            for (unsigned byte = 0; byte < 4; ++byte) {
                av[i][4*pair+byte] = uint8_t(ap>>(8*byte));
                bv[i][4*pair+byte] = uint8_t(bp>>(8*byte));
            }
        }
    }
    constexpr auto profile = Mode == 1 ? catena_mma_fp8_sim::Profile::Ada : catena_mma_fp8_sim::Profile::HopperBlackwell;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        c.elt[i] = catena_u32_bitcast_f32(catena_mma_fp8_sim::dot(
            av[i/2],bv[i%2],catena_f32_bitcast_u32(c.elt[i]),profile));
#else
    catena_assert(false); // Host parsing is supported; host MMA execution is not.
#endif
    return c;
}
#undef CATENA_MMA_FP8_NOINLINE

// Host dispatch selects the specialization; the native path cannot call the
// simulator or inherit its register/spill requirements.
template<int Mode = 0>
__device__ inline catena_mma_f32_acc_t catena_mma_fp8_f32(
    catena_mma_fp8_a_t a, catena_mma_fp8_b_t b, catena_mma_f32_acc_t c) {
    static_assert(Mode >= 0 && Mode <= 2, "invalid MMA implementation");
    if constexpr (Mode == 0) return catena_mma_fp8_native(a,b,c);
    else return catena_mma_fp8_simulate<Mode>(a,b,c);
}

