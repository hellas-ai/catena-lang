#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define __host__
#define __device__
using GPUError_t = int;
constexpr int GPUSuccess = 0;
constexpr int GPUMemcpyHostToDevice = 1, GPUMemcpyDeviceToHost = 2;
const char* GPUGetErrorString(int) { return "stub error"; }
int GPUSetDevice(int) { return 0; }
int GPUDeviceSynchronize() { return 0; }
int GPUMalloc(void** p, size_t n) { *p=malloc(n); return *p ? 0 : 1; }
int GPUFree(void* p) { free(p); return 0; }
int GPUMemcpy(void* dst, const void* src, size_t n, int) { memcpy(dst,src,n); return 0; }
