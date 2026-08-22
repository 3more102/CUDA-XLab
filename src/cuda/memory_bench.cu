#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
double bandwidth_gbps(std::size_t bytes,double ms){return ms>0.0?static_cast<double>(bytes)/(ms*1e6):0.0;}
__global__ void copy_kernel(const float*src,float*dst,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)dst[i]=src[i];}
}

void run_memory_benchmark(std::size_t bytes,int iterations){
  if(bytes<sizeof(float)||iterations<=0)throw std::invalid_argument("memory benchmark bytes/iterations must be positive");
  const std::size_t count=bytes/sizeof(float);bytes=count*sizeof(float);
  std::vector<float>pageable(count,1.0f);float*pinned=nullptr;CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pinned),bytes));std::fill(pinned,pinned+count,1.0f);DeviceBuffer<float>device(count),device2(count);CudaEventTimer t;
  auto timed_copy=[&](void*dst,const void*src,cudaMemcpyKind kind){CUDA_CHECK(cudaDeviceSynchronize());t.start();for(int i=0;i<iterations;++i)CUDA_CHECK(cudaMemcpy(dst,src,bytes,kind));return static_cast<double>(t.stop_ms())/iterations;};
  const double page_h2d=timed_copy(device.get(),pageable.data(),cudaMemcpyHostToDevice);
  const double pin_h2d=timed_copy(device.get(),pinned,cudaMemcpyHostToDevice);
  const double page_d2h=timed_copy(pageable.data(),device.get(),cudaMemcpyDeviceToHost);
  const double pin_d2h=timed_copy(pinned,device.get(),cudaMemcpyDeviceToHost);
  const double d2d=timed_copy(device2.get(),device.get(),cudaMemcpyDeviceToDevice);

  int dev=0;CUDA_CHECK(cudaGetDevice(&dev));cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,dev));
  float*managed=nullptr;double managed_roundtrip=0.0;const bool managed_supported=prop.managedMemory;
  if(managed_supported){CUDA_CHECK(cudaMallocManaged(&managed,bytes));std::fill(managed,managed+count,1.0f);t.start();for(int i=0;i<iterations;++i){CUDA_CHECK(cudaMemPrefetchAsync(managed,bytes,dev));CUDA_CHECK(cudaMemPrefetchAsync(managed,bytes,cudaCpuDeviceId));}managed_roundtrip=t.stop_ms()/iterations;}

  double zero_copy_ms=0.0;bool zero_copy=false;
  if(prop.canMapHostMemory){float*mapped_host=nullptr,*mapped_dev=nullptr;auto hs=cudaHostAlloc(reinterpret_cast<void**>(&mapped_host),bytes,cudaHostAllocMapped);if(hs==cudaSuccess){std::fill(mapped_host,mapped_host+count,1.0f);auto gs=cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_dev),mapped_host,0);if(gs==cudaSuccess){int block=256,grid=static_cast<int>(std::min<std::size_t>(65535,(count+block-1)/block));copy_kernel<<<grid,block>>>(mapped_dev,device.get(),count);CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());t.start();for(int i=0;i<iterations;++i)copy_kernel<<<grid,block>>>(mapped_dev,device.get(),count);CUDA_CHECK(cudaGetLastError());zero_copy_ms=t.stop_ms()/iterations;zero_copy=true;}else cudaGetLastError();cudaFreeHost(mapped_host);}else cudaGetLastError();}

  std::cout<<std::fixed<<std::setprecision(3)
           <<"[CUDA-XLab] Memory experiment ("<<bytes/(1024.0*1024.0)<<" MiB)\n"
           <<"Path / mode                   Time (ms)   Effective GB/s\n"
           <<"Pageable H2D                  "<<std::setw(9)<<page_h2d<<"   "<<bandwidth_gbps(bytes,page_h2d)<<'\n'
           <<"Pinned H2D                    "<<std::setw(9)<<pin_h2d<<"   "<<bandwidth_gbps(bytes,pin_h2d)<<'\n'
           <<"Pageable D2H                  "<<std::setw(9)<<page_d2h<<"   "<<bandwidth_gbps(bytes,page_d2h)<<'\n'
           <<"Pinned D2H                    "<<std::setw(9)<<pin_d2h<<"   "<<bandwidth_gbps(bytes,pin_d2h)<<'\n'
           <<"Device D2D                    "<<std::setw(9)<<d2d<<"   "<<bandwidth_gbps(bytes,d2d)<<'\n';
  if(managed_supported)std::cout<<"Managed GPU+CPU prefetch pair "<<std::setw(9)<<managed_roundtrip<<"   "<<bandwidth_gbps(2*bytes,managed_roundtrip)<<'\n';
  else std::cout<<"Managed Memory                 skipped (managedMemory=false)\n";
  if(zero_copy)std::cout<<"Mapped zero-copy kernel read      "<<std::setw(9)<<zero_copy_ms<<"   "<<bandwidth_gbps(bytes,zero_copy_ms)<<'\n';
  else std::cout<<"Mapped zero-copy                 skipped (canMapHostMemory=false)\n";

  if(managed)CUDA_CHECK(cudaFree(managed));CUDA_CHECK(cudaFreeHost(pinned));
}

} // namespace cudax
