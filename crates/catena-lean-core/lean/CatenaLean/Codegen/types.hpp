// Common native types and fatal checks. Program errors are ordinary ABI outputs.
#define CATENA_HD __host__ __device__
CATENA_HD inline void catena_assert(bool ok) {
    if (!ok) {
#if defined(__CUDA_ARCH__)
        __trap();
#elif defined(CATENA_DEVICE)
        __builtin_trap();
#else
        fprintf(stderr,"Catena native precondition failed\n");
        abort();
#endif
    }
}
struct catena_grid { uint64_t blocks, threads; };
CATENA_HD inline bool catena_grid_eq(catena_grid a,catena_grid b) { return a.blocks==b.blocks && a.threads==b.threads; }
CATENA_HD inline catena_grid catena_make_grid(uint64_t blocks,uint64_t threads) {
    catena_assert(blocks && threads && blocks<=UINT64_MAX/threads); return {blocks,threads};
}
