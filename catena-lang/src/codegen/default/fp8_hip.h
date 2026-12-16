struct catena_fp8_e4m3_t { uint8_t bits; };
struct catena_fp8_e4m3x4_t { uint32_t bits; };
static_assert(sizeof(catena_fp8_e4m3_t)==1 && alignof(catena_fp8_e4m3_t)==1,"E4M3 storage must be one byte");
static_assert(sizeof(catena_fp8_e4m3x4_t)==4,"four packed E4M3 values");
__host__ __device__ inline catena_fp8_e4m3_t catena_fp8_e4m3_from_f32(float value) {
    return {catena_fp8_portable::from_f32_bits(catena_f32_bitcast_u32(value))};
}
__host__ __device__ inline float catena_fp8_e4m3_to_f32(catena_fp8_e4m3_t value) {
    return catena_u32_bitcast_f32(catena_fp8_portable::to_f32_bits(value.bits));
}
__host__ __device__ inline catena_fp8_e4m3x4_t catena_fp8_pack4(float a, float b, float c, float d) {
    return {uint32_t(catena_fp8_e4m3_from_f32(a).bits) |
        (uint32_t(catena_fp8_e4m3_from_f32(b).bits)<<8) |
        (uint32_t(catena_fp8_e4m3_from_f32(c).bits)<<16) |
        (uint32_t(catena_fp8_e4m3_from_f32(d).bits)<<24)};
}
