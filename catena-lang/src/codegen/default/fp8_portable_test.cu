// Appended after the portable integer conversions; CUDA SDK is the independent oracle.
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
static float as_float(uint32_t x) { float f; __builtin_memcpy(&f,&x,4); return f; }
static uint32_t as_bits(float f) { uint32_t x; __builtin_memcpy(&x,&f,4); return x; }
static int check(uint32_t bits) {
    const uint8_t expected = __nv_fp8_e4m3(as_float(bits)).__x;
    const uint8_t actual = catena_fp8_portable::from_f32_bits(bits);
    if (expected != actual) { printf("conversion input=%08x expected=%02x actual=%02x\n",bits,expected,actual); return 1; }
    return 0;
}
int main() {
    for (unsigned i = 0; i < 256; ++i) {
        __nv_fp8_e4m3 value; value.__x = uint8_t(i);
        const uint32_t expected = as_bits(static_cast<float>(value));
        const uint32_t actual = catena_fp8_portable::to_f32_bits(uint8_t(i));
        if (expected != actual) { printf("decode %02x expected=%08x actual=%08x\n",i,expected,actual); return 2; }
        const uint16_t bf = __bfloat16_as_ushort(static_cast<__nv_bfloat16>(value));
        if (bf != uint16_t(actual >> 16)) return 3;
    }
    for (unsigned i = 0; i < 65536; ++i) {
        __nv_bfloat16 value = __ushort_as_bfloat16(uint16_t(i));
        if (check(as_bits(__bfloat162float(value)))) return 4;
        if (__nv_fp8_e4m3(value).__x != catena_fp8_portable::from_f32_bits(as_bits(__bfloat162float(value)))) return 5;
    }
    // Both sides of every midpoint, exact ties-to-even, and both input signs.
    for (unsigned i = 0; i < 126; ++i) {
        __nv_fp8_e4m3 lo,hi; lo.__x = uint8_t(i); hi.__x = uint8_t(i+1);
        const uint32_t midpoint = as_bits((float(lo)+float(hi))*0.5f);
        for (int delta = -1; delta <= 1; ++delta) {
            const uint32_t bits = uint32_t(int64_t(midpoint)+delta);
            if (check(bits) || check(bits | 0x80000000u)) return 6;
        }
    }
    uint64_t state = 20261215;
    uint32_t words[4]{};
    for (unsigned i = 0; i < 1000000; ++i) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z^(z>>30))*0xbf58476d1ce4e5b9ull; z = (z^(z>>27))*0x94d049bb133111ebull;
        words[i%4] = uint32_t(z^(z>>31));
        if (check(words[i%4])) return 7;
        if (i%4 == 3) {
            uint32_t packed = 0;
            for (unsigned j = 0; j < 4; ++j)
                packed |= uint32_t(catena_fp8_portable::from_f32_bits(words[j])) << (8*j);
            const auto native = __nv_fp8x4_e4m3(make_float4(as_float(words[0]),as_float(words[1]),as_float(words[2]),as_float(words[3]))).__x;
            if (packed != native) return 9;
        }
    }
    for (uint32_t x : {0u,0x80000000u,1u,0x80000001u,0x7f800000u,0xff800000u,0x7fc00001u,0xff800001u,0x43e00000u,0xc3e00000u})
        if (check(x)) return 8;
    puts("Portable E4M3 conversion matches CUDA: all bytes, BF16 values, midpoint boundaries, and 1M FP32 encodings");
}
