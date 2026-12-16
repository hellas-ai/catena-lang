// The caller seeds fresh logical identities before a synchronous invocation.
static thread_local uint64_t catena_next_identity = 1;
extern "C" void catena_set_next_identity(uint64_t next) noexcept {
    catena_next_identity = next;
}
inline catena_memory catena_mem_alloc(uint64_t bytes) {
    catena_assert(bytes<=PTRDIFF_MAX && catena_next_identity!=0);
    catena_memory memory{nullptr,bytes,catena_next_identity++};
    if(bytes) {
        void* data=nullptr;
        catena_gpu_check(@GPU@Malloc(&data,size_t(bytes)));
        memory.data=static_cast<uint8_t*>(data);
        catena_gpu_check(@GPU@Memset(data,0,size_t(bytes)));
        catena_gpu_check(@GPU@DeviceSynchronize());
    }
    return memory;
}
