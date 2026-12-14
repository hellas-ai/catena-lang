// Adapted from sim/rdna35_wmma/mma_bf16.hpp; native zero-sign correction included.
// Empirical MMA-Sim BF16 MMA profiles. No floating point arithmetic or GPU runtime.
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CATENA_MMA_HD __host__ __device__
#else
#define CATENA_MMA_HD
#endif

namespace catena_mma_sim {
enum class Profile { AmpereAda, HopperBlackwell };
constexpr int M = 16, N = 8, K = 16;
CATENA_MMA_HD constexpr int fraction_bits(Profile p) { return p == Profile::AmpereAda ? 24 : 25; }
CATENA_MMA_HD constexpr int group_size(Profile p) { return p == Profile::AmpereAda ? 8 : 16; }
CATENA_MMA_HD constexpr int zero_exponent(Profile p) { return p == Profile::AmpereAda ? -132 : -133; }
constexpr uint32_t nan_bits = 0x7fffffffu, infinity_bits = 0x7f800000u;

namespace detail {
struct Number {
    uint32_t sig;
    int exponent;
    bool negative, inf, nan;
};
CATENA_MMA_HD inline Number decode16(uint16_t x) {
    const int e = (x >> 7) & 255;
    const uint32_t f = x & 127;
    return {e ? 128u + f : f, e ? e - 127 : -126,
            bool(x & 0x8000), e == 255 && !f, e == 255 && bool(f)};
}
CATENA_MMA_HD inline Number decode32(uint32_t x) {
    const int e = (x >> 23) & 255;
    const uint32_t f = x & 0x7fffff;
    return {e ? 0x800000u + f : f, e ? e - 127 : -126,
            bool(x >> 31), e == 255 && !f, e == 255 && bool(f)};
}
CATENA_MMA_HD inline uint64_t shift(uint64_t x, int n) {
    // All left shifts used here fit in 64 bits; guard arbitrarily distant terms.
    return n >= 0 ? (n >= 64 ? 0 : x << n) : (n <= -64 ? 0 : x >> -n);
}
CATENA_MMA_HD inline int64_t aligned(uint64_t sig, int n, bool negative) {
    const int64_t v = static_cast<int64_t>(shift(sig, n));
    return negative ? -v : v;
}
CATENA_MMA_HD inline uint32_t encode(int64_t sum, int power) {
    if (!sum) return 0;
    const uint32_t sign = sum < 0 ? 0x80000000u : 0;
    const uint64_t mag = sum < 0 ? uint64_t(-sum) : uint64_t(sum);
    int high = 0;
    for (uint64_t t = mag; t >>= 1;) ++high;
    const int exponent = high + power;
    // MMA-Sim truncates in FP64 before converting to FP32: overflow is infinity.
    if (exponent > 127) return sign | infinity_bits;
    if (exponent < -126) {
        const uint32_t fraction = uint32_t(shift(mag, power + 149));
        // Native RTX Blackwell MMA canonicalizes an underflowed zero to +0.
        return fraction ? sign | fraction : 0;
    }
    return sign | (uint32_t(exponent + 127) << 23) |
           (uint32_t(shift(mag, 23 - high)) & 0x7fffff);
}
CATENA_MMA_HD inline uint32_t group(const uint16_t* a, const uint16_t* b,
                             uint32_t c, Profile profile, int count) {
    const Number cd = decode32(c);
    uint32_t products[16];
    int exponents[16];
    bool signs[16];
    bool invalid = cd.nan, positive_inf = cd.inf && !cd.negative;
    bool negative_inf = cd.inf && cd.negative;
    int maximum = cd.sig ? cd.exponent : zero_exponent(profile);
    for (int k = 0; k < count; ++k) {
        const Number ad = decode16(a[k]), bd = decode16(b[k]);
        const bool sign = ad.negative != bd.negative;
        invalid |= ad.nan || bd.nan || (ad.inf && !bd.sig) || (bd.inf && !ad.sig);
        if (ad.inf || bd.inf) {
            positive_inf |= !sign;
            negative_inf |= sign;
        }
        products[k] = ad.sig * bd.sig;
        signs[k] = sign;
        exponents[k] = products[k] ? ad.exponent + bd.exponent : zero_exponent(profile);
        if (exponents[k] > maximum) maximum = exponents[k];
    }
    if (invalid || (positive_inf && negative_inf)) return nan_bits;
    if (positive_inf || negative_inf) return (negative_inf ? 0x80000000u : 0) | infinity_bits;
    const int f = fraction_bits(profile);
    int64_t sum = aligned(cd.sig, cd.exponent - maximum + f - 23, cd.negative);
    for (int k = 0; k < count; ++k)
        sum += aligned(products[k], exponents[k] - maximum + f - 14, signs[k]);
    return encode(sum, maximum - f);
}
} // namespace detail

// Contiguous 16-element vectors, raw BF16 inputs and raw FP32 accumulator/result.
CATENA_MMA_HD inline uint32_t dot(const uint16_t* a, const uint16_t* b, uint32_t c, Profile profile) {
    const int group = group_size(profile);
    for (int k = 0; k < K; k += group) c = detail::group(a + k, b + k, c, profile, group);
    return c;
}
// A[m*16+k], B-column-major[n*16+k], C/D[m*8+n]. D must not alias inputs.
CATENA_MMA_HD inline void tile(const uint16_t* a, const uint16_t* bt, const uint32_t* c,
                        uint32_t* d, Profile profile) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) d[m*N+n] = dot(a+m*K, bt+n*K, c[m*N+n], profile);
}
} // namespace catena_mma_sim
#undef CATENA_MMA_HD
