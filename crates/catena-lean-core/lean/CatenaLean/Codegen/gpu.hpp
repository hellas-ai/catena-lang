
#include <stdio.h>
#include <stdlib.h>
inline void catena_gpu_check(@GPU@Error_t e) {
    if(e!=@GPU@Success) {
        fprintf(stderr,"Catena @GPU@ error: %s\n",@GPU@GetErrorString(e));
        abort();
    }
}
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
