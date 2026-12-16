
inline void catena_gpu_check(@GPU@Error_t e) {
    if(e!=@GPU@Success) { fprintf(stderr,"GPU error: %s\n",@GPU@GetErrorString(e)); abort(); }
}
inline uint8_t catena_host_load(catena_memory m,uint64_t i) {
    catena_assert(i<m.bytes); uint8_t x; catena_gpu_check(@GPU@Memcpy(&x,m.data+i,1,@GPU@MemcpyDeviceToHost)); return x;
}
inline void catena_host_store(catena_memory m,uint64_t i,uint8_t x) {
    catena_assert(i<m.bytes); catena_gpu_check(@GPU@Memcpy(m.data+i,&x,1,@GPU@MemcpyHostToDevice));
}
struct catena_nat_upload {
    uint32_t* p; uint64_t count;
    explicit catena_nat_upload(const catena_nat& x): p(nullptr),count(x.n) {
        if(count) { catena_gpu_check(@GPU@Malloc(reinterpret_cast<void**>(&p),x.n*sizeof(uint32_t)));
            catena_gpu_check(@GPU@Memcpy(p,x.p,x.n*sizeof(uint32_t),@GPU@MemcpyHostToDevice)); }
    }
    ~catena_nat_upload() { if(p)catena_gpu_check(@GPU@Free(p)); }
    catena_nat_upload(const catena_nat_upload&)=delete;
    catena_nat_upload& operator=(const catena_nat_upload&)=delete;
    catena_nat_view view() const { return {p,count}; }
};
inline size_t catena_shared_append(size_t& total,uint64_t bytes) {
    catena_assert(bytes<=SIZE_MAX-total); size_t offset=total; total+=size_t(bytes); return offset;
}
inline void catena_check_launch(catena_grid g,size_t shared) {
    catena_make_grid(g.blocks,g.threads);
    int device=0; catena_gpu_check(@GPU@GetDevice(&device)); @PROPERTIES@ prop{};
    catena_gpu_check(@GPU@GetDeviceProperties(&prop,device));
    catena_assert(g.blocks<=uint64_t(prop.maxGridSize[0]) && g.threads<=uint64_t(prop.maxThreadsDim[0]) &&
        g.threads<=uint64_t(prop.maxThreadsPerBlock) && shared<=size_t(prop.sharedMemPerBlock));
}
