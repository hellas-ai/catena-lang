// Scalar operations matching the Lean semantics. No compiler fast-math.
CATENA_HD inline uint64_t catena_div(uint64_t a,uint64_t b) { catena_assert(b!=0); return a/b; }
CATENA_HD inline uint64_t catena_mod(uint64_t a,uint64_t b) { catena_assert(b!=0); return a%b; }
CATENA_HD inline bool catena_and(bool a,bool b) { return a & b; }
CATENA_HD inline float catena_f32(uint64_t bits) { uint32_t u=uint32_t(bits); float f; memcpy(&f,&u,4); return f; }
CATENA_HD inline uint64_t catena_bits(float f) { uint32_t u; memcpy(&u,&f,4); return uint64_t(u); }
CATENA_HD inline float catena_fadd(float a,float b) { volatile float r=a+b; return r; }
CATENA_HD inline float catena_fsub(float a,float b) { volatile float r=a-b; return r; }
CATENA_HD inline float catena_fmul(float a,float b) { volatile float r=a*b; return r; }
CATENA_HD inline float catena_fdiv(float a,float b) { volatile float r=a/b; return r; }
CATENA_HD inline float catena_neg(float x) { return -x; }
CATENA_HD inline float catena_max(float a,float b) { return a<b ? b:a; }
CATENA_HD inline uint16_t catena_to_bf16(float x) {
    uint32_t u=uint32_t(catena_bits(x));
    if((u&0x7fffffffU)>0x7f800000U) return uint16_t((u>>16)|0x40U);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16);
}
CATENA_HD inline float catena_from_bf16(uint16_t x) { return catena_f32(uint32_t(x)<<16); }
