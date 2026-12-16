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
struct catena_nat_view { const uint32_t* limbs; uint64_t count; };
// Arbitrary precision naturals on both host and device. Owning values never
// cross the launch ABI: the launcher uploads limbs and passes a non-owning view.
class catena_nat {
public:
    uint32_t* p; size_t n;
    CATENA_HD catena_nat(): p(nullptr), n(0) {}
    CATENA_HD static uint32_t* allocate(size_t n) {
        catena_assert(n <= SIZE_MAX/sizeof(uint32_t));
        auto p = n ? static_cast<uint32_t*>(malloc(n*sizeof(uint32_t))) : nullptr;
        catena_assert(!n || p); for(size_t i=0;i<n;++i) p[i]=0; return p;
    }
    CATENA_HD explicit catena_nat(uint64_t x): p(nullptr), n(x>UINT32_MAX ? 2 : (x ? 1 : 0)) {
        p=allocate(n); if(n) p[0]=uint32_t(x); if(n>1) p[1]=uint32_t(x>>32);
    }
    CATENA_HD explicit catena_nat(catena_nat_view v): p(nullptr), n(size_t(v.count)) {
        catena_assert(v.count <= SIZE_MAX && (!n || v.limbs));
        p=allocate(n); for(size_t i=0;i<n;++i) p[i]=v.limbs[i]; trim();
    }
    CATENA_HD catena_nat(const catena_nat& x): p(allocate(x.n)), n(x.n) { for(size_t i=0;i<n;++i)p[i]=x.p[i]; }
    CATENA_HD ~catena_nat() { free(p); }
    CATENA_HD catena_nat& operator=(const catena_nat& x) {
        if(this!=&x) { auto q=allocate(x.n); for(size_t i=0;i<x.n;++i)q[i]=x.p[i]; free(p); p=q; n=x.n; } return *this;
    }
    CATENA_HD void trim() { while(n && p[n-1]==0)--n; }
    CATENA_HD uint64_t low64() const { return (n ? uint64_t(p[0]) : 0) | (n>1 ? uint64_t(p[1])<<32 : 0); }
    CATENA_HD catena_nat_view view() const { return {p,uint64_t(n)}; }
    CATENA_HD static catena_nat sized(size_t n) { catena_nat r; r.n=n; r.p=allocate(n); return r; }
    CATENA_HD friend int compare(const catena_nat& a,const catena_nat& b) {
        if(a.n!=b.n)return a.n<b.n ? -1:1;
        for(size_t i=a.n;i>0;--i) if(a.p[i-1]!=b.p[i-1])return a.p[i-1]<b.p[i-1] ? -1:1;
        return 0;
    }
    CATENA_HD friend bool operator==(const catena_nat& a,const catena_nat& b) { return compare(a,b)==0; }
    CATENA_HD friend bool operator<=(const catena_nat& a,const catena_nat& b) { return compare(a,b)<=0; }
    CATENA_HD friend catena_nat operator+(const catena_nat& a,const catena_nat& b) {
        size_t n=a.n>b.n?a.n:b.n; catena_assert(n<SIZE_MAX); auto r=sized(n+1); uint64_t carry=0;
        for(size_t i=0;i<n;++i) { uint64_t x=carry+(i<a.n?a.p[i]:0)+(uint64_t)(i<b.n?b.p[i]:0); r.p[i]=uint32_t(x); carry=x>>32; }
        r.p[n]=uint32_t(carry); r.trim(); return r;
    }
    CATENA_HD friend catena_nat operator-(const catena_nat& a,const catena_nat& b) {
        if(compare(a,b)<=0)return catena_nat(); auto r=sized(a.n); uint64_t borrow=0;
        for(size_t i=0;i<a.n;++i) { uint64_t sub=(i<b.n?uint64_t(b.p[i]):0)+borrow; uint64_t x=a.p[i]; r.p[i]=uint32_t(x-sub); borrow=x<sub; }
        r.trim(); return r;
    }
    CATENA_HD friend catena_nat operator*(const catena_nat& a,const catena_nat& b) {
        if(!a.n||!b.n)return catena_nat(); catena_assert(a.n<=SIZE_MAX-b.n); auto r=sized(a.n+b.n);
        for(size_t i=0;i<a.n;++i) { uint64_t carry=0;
            for(size_t j=0;j<b.n;++j) { uint64_t x=uint64_t(a.p[i])*b.p[j]+r.p[i+j]+carry; r.p[i+j]=uint32_t(x); carry=x>>32; }
            r.p[i+b.n]=uint32_t(carry);
        } r.trim(); return r;
    }
    CATENA_HD void shift_add(uint32_t bit) {
        catena_assert(n<SIZE_MAX); auto q=allocate(n+1); uint64_t carry=bit;
        for(size_t i=0;i<n;++i) { uint64_t x=(uint64_t(p[i])<<1)|carry; q[i]=uint32_t(x); carry=x>>32; }
        q[n]=uint32_t(carry); free(p); p=q; ++n; trim();
    }
    CATENA_HD static void divmod(const catena_nat& a,const catena_nat& b,catena_nat& q,catena_nat& r) {
        q=catena_nat(); r=catena_nat(); if(!b.n) { r=a; return; }
        q=sized(a.n);
        for(size_t i=a.n;i>0;--i) for(int bit=31;bit>=0;--bit) {
            r.shift_add((a.p[i-1]>>bit)&1U);
            if(compare(r,b)>=0) { r=r-b; q.p[i-1]|=uint32_t(1)<<bit; }
        } q.trim();
    }
    CATENA_HD friend catena_nat operator/(const catena_nat& a,const catena_nat& b) { catena_nat q,r; divmod(a,b,q,r); return q; }
    CATENA_HD friend catena_nat operator%(const catena_nat& a,const catena_nat& b) { catena_nat q,r; divmod(a,b,q,r); return r; }
    CATENA_HD static catena_nat decimal(const char* s) {
        catena_nat r; for(;*s;++s) { catena_assert(*s>='0'&&*s<='9'); r=r*catena_nat(10)+catena_nat(uint64_t(*s-'0')); } return r;
    }
};
struct catena_memory { uint8_t* data; uint64_t bytes; uint64_t identity; };
struct catena_grid { uint64_t blocks, threads; };
struct catena_value { uint32_t kind; uint64_t bits; catena_memory memory; catena_grid grid; catena_nat_view nat; };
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
    if(!r)return; for(uint64_t i=0;i<r->count;++i) if(r->values[i].kind==2)free(const_cast<uint32_t*>(r->values[i].nat.limbs));
    free(r->values); *r={false,0,nullptr};
}
inline catena_value catena_pack_bits(uint32_t kind,uint64_t bits) { catena_value v{}; v.kind=kind; v.bits=bits; return v; }
inline catena_value catena_pack_u8(uint8_t x) { return catena_pack_bits(0,x); }
inline catena_value catena_pack_u64(uint64_t x) { return catena_pack_bits(1,x); }
inline catena_value catena_pack_f32(float x) { return catena_pack_bits(3,catena_bits(x)); }
inline catena_value catena_pack_bf16(uint16_t x) { return catena_pack_bits(4,x); }
inline catena_value catena_pack_nat(const catena_nat& x) {
    catena_value v{}; v.kind=2; auto p=catena_nat::allocate(x.n); for(size_t i=0;i<x.n;++i)p[i]=x.p[i]; v.nat={p,uint64_t(x.n)}; return v;
}
inline catena_value catena_pack_grid(catena_grid x) { catena_value v{}; v.kind=5; v.grid=x; return v; }
inline catena_value catena_pack_memory(uint32_t kind,catena_memory x) { catena_value v{}; v.kind=kind; v.memory=x; return v; }
inline void catena_check_buffer(catena_memory m) { catena_assert(m.bytes<=SIZE_MAX && (!m.bytes||m.data)); }
inline void catena_check_disjoint(catena_memory a,catena_memory b) {
    catena_assert(a.identity!=b.identity);
    uintptr_t x=reinterpret_cast<uintptr_t>(a.data), y=reinterpret_cast<uintptr_t>(b.data);
    catena_assert(a.bytes<=UINTPTR_MAX-x && b.bytes<=UINTPTR_MAX-y);
    catena_assert(!a.bytes||!b.bytes||x+a.bytes<=y||y+b.bytes<=x);
}
