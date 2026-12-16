// Adapted from sim/rdna35_wmma/mma_fp8.hpp; E4M3FN Ada and Hopper/Blackwell models.
// Empirical MMA-Sim E4M3FN MMA profiles. No floating-point arithmetic or GPU runtime.
#include <cstdint>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CATENA_MMA_FP8_HD __host__ __device__
#else
#define CATENA_MMA_FP8_HD
#endif

namespace catena_mma_fp8_sim {
enum class Profile { Ada, HopperBlackwell };
constexpr int M = 16, N = 8, K = 32;
CATENA_MMA_FP8_HD constexpr int fraction_bits(Profile p) { return p == Profile::Ada ? 13 : 25; }
CATENA_MMA_FP8_HD constexpr int output_fraction_bits(Profile p) { return p == Profile::Ada ? 13 : 23; }
CATENA_MMA_FP8_HD constexpr int group_size(Profile p) { return p == Profile::Ada ? 16 : 32; }
CATENA_MMA_FP8_HD constexpr int zero_exponent(Profile p) { return p == Profile::Ada ? -132 : -133; }
constexpr uint32_t nan_bits = 0x7fffffffu, infinity_bits = 0x7f800000u;
namespace detail {
struct Number { uint32_t sig; int exponent; bool negative, inf, nan; };
CATENA_MMA_FP8_HD inline Number decode8(uint8_t x) {
    const int e = (x >> 3) & 15;
    const uint32_t f = x & 7;
    // E4M3FN: e=15,f=0..6 are finite; only 0x7f/0xff are NaNs. No infinities.
    return {e ? 8u+f : f, e ? e-7 : -6, bool(x & 128), false, e == 15 && f == 7};
}
CATENA_MMA_FP8_HD inline Number decode32(uint32_t x) {
    const int e = (x >> 23) & 255;
    const uint32_t f = x & 0x7fffff;
    return {e ? 0x800000u+f : f, e ? e-127 : -126, bool(x >> 31), e == 255 && !f, e == 255 && bool(f)};
}
CATENA_MMA_FP8_HD inline uint64_t shift(uint64_t x, int n) {
    // Left shifts of nonzero terms fit in 64 bits; very distant terms truncate to zero.
    return n >= 0 ? (n >= 64 ? 0 : x << n) : (n <= -64 ? 0 : x >> -n);
}
CATENA_MMA_FP8_HD inline int64_t aligned(uint64_t sig, int n, bool negative) {
    const int64_t value = static_cast<int64_t>(shift(sig,n));
    return negative ? -value : value;
}
CATENA_MMA_FP8_HD inline uint32_t encode(int64_t sum, int power, int fraction) {
    if (!sum) return 0;
    const uint32_t sign = sum < 0 ? 0x80000000u : 0;
    const uint64_t mag = sum < 0 ? uint64_t(-sum) : uint64_t(sum);
    int high = 0;
    for (uint64_t t = mag; t >>= 1;) ++high;
    const int exponent = high+power;
    if (exponent > 127) return sign | infinity_bits;
    if (exponent < -126) {
        const uint32_t mantissa = uint32_t(shift(mag,power+126+fraction)) << (23-fraction);
        return mantissa ? sign | mantissa : 0;
    }
    const uint32_t mantissa = uint32_t(shift(mag,fraction-high)) << (23-fraction);
    return sign | (uint32_t(exponent+127)<<23) | (mantissa & 0x7fffff);
}
CATENA_MMA_FP8_HD inline uint32_t group(const uint8_t* a, const uint8_t* b, uint32_t c, Profile profile, int count) {
    const Number cd = decode32(c);
    uint32_t products[32]; int exponents[32]; bool signs[32];
    bool invalid = cd.nan;
    int maximum = cd.sig ? cd.exponent : zero_exponent(profile);
    for (int k = 0; k < count; ++k) {
        const Number ad = decode8(a[k]), bd = decode8(b[k]);
        invalid |= ad.nan || bd.nan;
        products[k] = ad.sig*bd.sig;
        signs[k] = ad.negative != bd.negative;
        exponents[k] = products[k] ? ad.exponent+bd.exponent : zero_exponent(profile);
        if (exponents[k] > maximum) maximum = exponents[k];
    }
    if (invalid) return nan_bits;
    if (cd.inf) return (cd.negative ? 0x80000000u : 0) | infinity_bits;
    const int f = fraction_bits(profile);
    int64_t sum = aligned(cd.sig,cd.exponent-maximum+f-23,cd.negative);
    for (int k = 0; k < count; ++k)
        sum += aligned(products[k],exponents[k]-maximum+f-6,signs[k]);
    return encode(sum,maximum-f,output_fraction_bits(profile));
}
} // namespace detail

// Contiguous 32-element raw E4M3FN vectors and raw FP32 accumulator/result bits.
CATENA_MMA_FP8_HD inline uint32_t dot(const uint8_t* a, const uint8_t* b, uint32_t c, Profile profile) {
    const int size = group_size(profile);
    for (int k = 0; k < K; k += size) c = detail::group(a+k,b+k,c,profile,size);
    return c;
}
// A[m*32+k], B-column-major[n*32+k], C/D[m*8+n]. D must not alias inputs.
CATENA_MMA_FP8_HD inline void tile(const uint8_t* a, const uint8_t* bt, const uint32_t* c, uint32_t* d, Profile profile) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) d[m*N+n] = dot(a+m*K,bt+n*K,c[m*N+n],profile);
}
} // namespace catena_mma_fp8_sim
#undef CATENA_MMA_FP8_HD
