#pragma once
// CPU test harness only. This exercises generated bodies and block barriers;
// it is not a CUDA/HIP compiler or GPU-device validation.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <unordered_set>
inline std::unordered_set<void*> test_allocations;
inline size_t test_frees=0;
inline size_t test_free_calls=0;
#define __host__
#define __device__
#define __global__
struct dim3 { unsigned x,y,z; dim3(unsigned x=1,unsigned y=1,unsigned z=1):x(x),y(y),z(z){} };
inline thread_local dim3 threadIdx,blockIdx,blockDim,gridDim;
struct test_barrier_type {
    std::mutex mutex; std::condition_variable cv; unsigned count=0,generation=0,total;
    explicit test_barrier_type(unsigned total):total(total){}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex); auto g=generation;
        if(++count==total) {count=0;++generation;cv.notify_all();}
        else cv.wait(lock,[&]{return generation!=g;});
    }
};
inline thread_local test_barrier_type* test_barrier;
inline thread_local unsigned char* test_shared;
inline void __syncthreads(){test_barrier->wait();}
template<class F,class... Args> void test_launch(dim3 grid,dim3 block,size_t bytes,F fn,Args... args) {
    for(unsigned b=0;b<grid.x;++b) {
        std::vector<unsigned char> storage(bytes); test_barrier_type barrier(block.x);
        std::vector<std::thread> threads;
        for(unsigned t=0;t<block.x;++t) threads.emplace_back([=,&barrier,&storage]{
            gridDim=grid; blockDim=block; blockIdx=dim3(b,0,0);threadIdx=dim3(t,0,0);
            test_barrier=&barrier;test_shared=storage.data(); fn(args...);
        });
        for(auto& thread:threads)thread.join();
    }
}
using cudaError_t=int; constexpr int cudaSuccess=0;
constexpr int cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
struct cudaDeviceProp { int maxGridSize[3]={2147483647,65535,65535}; int maxThreadsDim[3]={1024,1024,64}; int maxThreadsPerBlock=1024; size_t sharedMemPerBlock=49152; };
inline const char* cudaGetErrorString(int){return "test error";}
inline int cudaGetDevice(int* d){*d=0;return 0;}
inline int cudaGetDeviceProperties(cudaDeviceProp* p,int){*p=cudaDeviceProp{};return 0;}
inline int cudaMalloc(void** p,size_t n){*p=malloc(n);if(*p)test_allocations.insert(*p);return *p?0:1;}
// Body-simulation tests also use stack/vector storage as fake device memory.
// Only cudaMalloc allocations have a physical allocation to release here.
inline int cudaFree(void* p){++test_free_calls;if(test_allocations.erase(p)){++test_frees;free(p);}return 0;}
inline int cudaMemset(void* p,int value,size_t n){memset(p,value,n);return 0;}
inline int cudaMemcpy(void* dst,const void* src,size_t n,int){memcpy(dst,src,n);return 0;}
inline int cudaDeviceSynchronize(){return 0;}
inline int cudaGetLastError(){return 0;}
using hipError_t=int; using hipDeviceProp_t=cudaDeviceProp;
constexpr int hipSuccess=0,hipMemcpyHostToDevice=1,hipMemcpyDeviceToHost=2;
inline const char* hipGetErrorString(int e){return cudaGetErrorString(e);}
inline int hipGetDevice(int* d){return cudaGetDevice(d);}
inline int hipGetDeviceProperties(hipDeviceProp_t* p,int d){return cudaGetDeviceProperties(p,d);}
inline int hipMalloc(void** p,size_t n){return cudaMalloc(p,n);}
inline int hipFree(void* p){return cudaFree(p);}
inline int hipMemset(void* p,int value,size_t n){return cudaMemset(p,value,n);}
inline int hipMemcpy(void* d,const void* s,size_t n,int k){return cudaMemcpy(d,s,n,k);}
inline int hipDeviceSynchronize(){return 0;}
inline int hipGetLastError(){return 0;}
