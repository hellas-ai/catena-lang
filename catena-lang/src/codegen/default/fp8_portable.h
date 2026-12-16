// E4M3FN conversion matching CUDA RNE/SATFINITE, independent of FP8 SDK types.
namespace catena_fp8_portable {
__host__ __device__ inline uint32_t to_f32_bits(uint8_t value) {
    const uint32_t sign = uint32_t(value & 128) << 24;
    const int exponent = (value >> 3) & 15;
    const uint32_t fraction = value & 7;
    if ((value & 127) == 127) return 0x7fffffffu;
    if (exponent) return sign | (uint32_t(exponent+120)<<23) | (fraction<<20);
    if (!fraction) return sign;
    int high = 0;
    for (uint32_t t = fraction; t >>= 1;) ++high;
    return sign | (uint32_t(high+118)<<23) | ((fraction << (23-high)) & 0x7fffff);
}
__host__ __device__ inline uint8_t from_f32_bits(uint32_t value) {
    const uint32_t magnitude = value & 0x7fffffff;
    const uint8_t sign = uint8_t((value >> 24) & 128);
    if (magnitude > 0x7f800000u) return 0x7f; // Both signs of NaN become positive NaN.
    if (magnitude >= 0x43e00000u) return uint8_t(sign | 0x7e); // Saturate at 448, including infinities.
    const int field = int(magnitude >> 23);
    const int exponent = field ? field-127 : -126;
    const uint32_t sig = (magnitude & 0x7fffff) | (field ? 0x800000u : 0);
    const int shift = exponent < -6 ? 14-exponent : 20;
    if (shift > 24) return sign;
    uint32_t rounded = sig >> shift;
    const uint32_t remainder = sig & ((1u << shift)-1);
    const uint32_t half = 1u << (shift-1);
    if (remainder > half || (remainder == half && (rounded & 1))) ++rounded;
    if (exponent < -6) return uint8_t(sign | rounded); // Includes carry into the minimum normal.
    const uint32_t encoding = uint32_t(exponent+7)*8 + rounded-8;
    return uint8_t(sign | encoding); // rounded=16 naturally carries into the next exponent.
}
} // namespace catena_fp8_portable
