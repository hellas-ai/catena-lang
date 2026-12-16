// Self-contained CatenaLean runtime representations. No compiler fast-math.
#define CATENA_HD __host__ __device__
CATENA_HD inline void catena_assert(bool ok) {
    if (!ok) {
#if defined(CATENA_DEVICE)
        __builtin_trap();
#else
        abort();
#endif
    }
}
struct catena_memory { uint8_t* data; uint64_t bytes; uint64_t identity; };
struct catena_grid { uint64_t blocks, threads; };
struct catena_value { uint32_t kind; uint64_t bits; catena_memory memory; };
struct catena_result { bool returned; uint64_t count; catena_value* values; };
CATENA_HD inline uint64_t catena_div(uint64_t a,uint64_t b) { catena_assert(b!=0); return a/b; }
CATENA_HD inline uint64_t catena_mod(uint64_t a,uint64_t b) { catena_assert(b!=0); return a%b; }
CATENA_HD inline bool catena_and(bool a,bool b) { return a & b; }
CATENA_HD inline bool catena_grid_eq(catena_grid a,catena_grid b) { return a.blocks==b.blocks && a.threads==b.threads; }
CATENA_HD inline catena_grid catena_make_grid(uint64_t blocks,uint64_t threads) {
    catena_assert(blocks && threads && blocks<=UINT64_MAX/threads); return {blocks,threads};
}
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
CATENA_HD inline uint8_t catena_device_load(catena_memory m,uint64_t i) { catena_assert(i<m.bytes); return m.data[i]; }
CATENA_HD inline void catena_device_store(catena_memory m,uint64_t i,uint8_t x) { catena_assert(i<m.bytes); m.data[i]=x; }
inline void catena_begin_result(catena_result* r,bool returned,uint64_t count) {
    catena_assert(r && count<=SIZE_MAX/sizeof(catena_value));
    r->returned=returned; r->count=count;
    r->values=count ? static_cast<catena_value*>(calloc(size_t(count),sizeof(catena_value))) : nullptr;
    catena_assert(!count||r->values);
}
extern "C" void catena_result_free(catena_result* r) {
    if(!r)return;
    free(r->values); *r={false,0,nullptr};
}
inline catena_value catena_pack_bits(uint32_t kind,uint64_t bits) { catena_value v{}; v.kind=kind; v.bits=bits; return v; }
inline catena_value catena_pack_bool(uint8_t x) { return catena_pack_bits(8,x); }
inline catena_value catena_pack_u16(uint16_t x) { return catena_pack_bits(9,x); }
inline catena_value catena_pack_u32(uint32_t x) { return catena_pack_bits(10,x); }
inline catena_value catena_pack_u64(uint64_t x) { return catena_pack_bits(1,x); }
inline catena_value catena_pack_f32(float x) { return catena_pack_bits(3,catena_bits(x)); }
inline catena_value catena_pack_mem(catena_memory x) { catena_value v{}; v.kind=6; v.memory=x; return v; }
inline void catena_check_buffer(catena_memory m) { catena_assert(m.bytes<=SIZE_MAX && (!m.bytes||m.data)); }
inline void catena_check_disjoint(catena_memory a,catena_memory b) {
    catena_assert(a.identity!=b.identity);
    uintptr_t x=reinterpret_cast<uintptr_t>(a.data), y=reinterpret_cast<uintptr_t>(b.data);
    catena_assert(a.bytes<=UINTPTR_MAX-x && b.bytes<=UINTPTR_MAX-y);
    catena_assert(!a.bytes||!b.bytes||x+a.bytes<=y||y+b.bytes<=x);
}
