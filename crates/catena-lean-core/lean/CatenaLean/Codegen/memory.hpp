// Memory descriptors and byte access; ownership is lowered by the compiler.
struct catena_memory { uint8_t* data; uint64_t bytes; uint64_t identity; };
CATENA_HD inline uint8_t catena_device_load(catena_memory m,uint64_t i) { catena_assert(i<m.bytes); return m.data[i]; }
CATENA_HD inline void catena_device_store(catena_memory m,uint64_t i,uint8_t x) { catena_assert(i<m.bytes); m.data[i]=x; }
inline void catena_check_buffer(catena_memory m) { catena_assert(m.bytes<=SIZE_MAX && (!m.bytes||m.data)); }
inline void catena_check_disjoint(catena_memory a,catena_memory b) {
    catena_assert(a.identity!=b.identity);
    uintptr_t x=reinterpret_cast<uintptr_t>(a.data), y=reinterpret_cast<uintptr_t>(b.data);
    catena_assert(a.bytes<=UINTPTR_MAX-x && b.bytes<=UINTPTR_MAX-y);
    catena_assert(!a.bytes||!b.bytes||x+a.bytes<=y||y+b.bytes<=x);
}
inline uint8_t catena_host_load(catena_memory m,uint64_t i) {
    catena_assert(i<m.bytes); uint8_t x; catena_gpu_check(@GPU@Memcpy(&x,m.data+i,1,@GPU@MemcpyDeviceToHost)); return x;
}
inline void catena_host_store(catena_memory m,uint64_t i,uint8_t x) {
    catena_assert(i<m.bytes); catena_gpu_check(@GPU@Memcpy(m.data+i,&x,1,@GPU@MemcpyHostToDevice));
}
inline void catena_mem_free(catena_memory memory) {
    if(memory.data) catena_gpu_check(@GPU@Free(memory.data));
}
