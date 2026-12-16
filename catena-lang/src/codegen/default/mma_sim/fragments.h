// Preserve PTX register/lane layout on CUDA and on width-32 HIP subgroups.
// A complete, converged group of 32 lanes must execute every shuffle.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CATENA_MMA_NOINLINE __noinline__
#else
#define CATENA_MMA_NOINLINE __attribute__((noinline))
#endif
template<int Mode>
__device__ CATENA_MMA_NOINLINE catena_mma_f32_acc_t catena_mma_bf16_simulate(
    catena_mma_bf16_a_t a, catena_mma_bf16_b_t b, catena_mma_f32_acc_t c) {
    static_assert(Mode == 1 || Mode == 2, "MMA simulation profile must be selected at compile time");
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const unsigned linear = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned lane = linear & 31u, group = lane / 4, thread = lane % 4;
    uint16_t av[2][16], bv[2][16];
    #pragma unroll
    for (unsigned pair = 0; pair < 8; ++pair) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const uint32_t own_a = a.pair[2*(pair/4)+i], own_b = b.pair[pair/4];
            const unsigned source_a = group*4 + pair%4;
            const unsigned source_b = (2*thread+i)*4 + pair%4;
#if defined(__CUDA_ARCH__)
            const uint32_t ap = __shfl_sync(0xffffffffu,own_a,source_a,32);
            const uint32_t bp = __shfl_sync(0xffffffffu,own_b,source_b,32);
#else
            const uint32_t ap = __shfl(own_a,source_a,32);
            const uint32_t bp = __shfl(own_b,source_b,32);
#endif
            av[i][2*pair] = uint16_t(ap); av[i][2*pair+1] = uint16_t(ap>>16);
            bv[i][2*pair] = uint16_t(bp); bv[i][2*pair+1] = uint16_t(bp>>16);
        }
    }
    constexpr auto profile = Mode == 1 ? catena_mma_sim::Profile::AmpereAda : catena_mma_sim::Profile::HopperBlackwell;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        c.elt[i] = catena_u32_bitcast_f32(catena_mma_sim::dot(
            av[i/2],bv[i%2],catena_f32_bitcast_u32(c.elt[i]),profile));
#else
    catena_assert(false); // Host parsing is supported; host MMA execution is not.
#endif
    return c;
}
#undef CATENA_MMA_NOINLINE

// Host dispatch selects the specialization; the native path cannot call the
// simulator or inherit its register/spill requirements.
template<int Mode = 0>
__device__ inline catena_mma_f32_acc_t catena_mma_bf16_f32(
    catena_mma_bf16_a_t a, catena_mma_bf16_b_t b, catena_mma_f32_acc_t c) {
    static_assert(Mode >= 0 && Mode <= 2, "invalid MMA implementation");
    if constexpr (Mode == 0) return catena_mma_bf16_native(a,b,c);
    else return catena_mma_bf16_simulate<Mode>(a,b,c);
}

#include <stdlib.h>
#include <string.h>
// Read for every affected host launch, never during code generation or caching.
// Explicit profiles also allow HIP to reproduce a chosen NVIDIA generation.
inline int catena_mma_emulation_mode() {
    const char* value = getenv("CATENA_MMA_EMULATE");
    if (!value) return 0;
    if (strcmp(value,"ampere-ada") == 0 || strcmp(value,"ada") == 0) return 1;
    if (strcmp(value,"hopper-blackwell") == 0) return 2;
    if (strcmp(value,"1") != 0) return 0;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    // Query the current device: the PTX target can be sm_80 while JIT-running
    // on Blackwell, and callers may switch devices in an already-loaded module.
    int device = 0;
    catena_gpu_check(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    catena_gpu_check(cudaGetDeviceProperties(&properties,device));
    return properties.major >= 9 ? 2 : 1;
#else
    return 2; // HIP defaults to the hardware-validated Hopper/Blackwell profile.
#endif
}
