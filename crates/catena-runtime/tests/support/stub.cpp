#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <map>
static thread_local int current_device=0;
static std::map<void*, int> owners;
static bool fail_sync=false;
#define __host__
#define __device__
using GPUError_t = int;
constexpr int GPUSuccess = 0;
constexpr int GPUMemcpyHostToDevice = 1, GPUMemcpyDeviceToHost = 2;
extern "C" const char* GPUGetErrorString(int) { return "stub error"; }
extern "C" int GPUSetDevice(int device) { current_device=device; return 0; }
extern "C" int GPUDeviceSynchronize() { if(fail_sync) { fail_sync=false; return 1; } return 0; }
static uint64_t allocations=0, frees=0, uploads=0, downloads=0;
extern "C" int GPUMalloc(void** p, size_t n) { if(n==17) return 1; *p=malloc(n); if(*p) { ++allocations; owners[*p]=current_device; } return *p ? 0 : 1; }
extern "C" int GPUFree(void* p) { if(p) { if(!owners.count(p) || owners[p]!=current_device) return 1; ++frees; owners.erase(p); } free(p); return 0; }
extern "C" int GPUMemcpy(void* dst, const void* src, size_t n, int direction) { if(direction==GPUMemcpyHostToDevice) { if(n && static_cast<const uint8_t*>(src)[0]==238) return 1; ++uploads; } else ++downloads; memcpy(dst,src,n); return 0; }
extern "C" int GPUMemset(void* p, int value, size_t n) { if(n==13) return 1; memset(p,value,n); return 0; }

extern "C" void gpu_stats(uint64_t* out) { out[0]=allocations; out[1]=frees; out[2]=uploads; out[3]=downloads; }

extern "C" void gpu_fail_sync_once() { fail_sync=true; }
