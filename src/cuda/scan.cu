#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <random>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
__global__ void scan_step(const float*in,float*out,std::size_t n,std::size_t off){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){float v=in[i];if(i>=off)v+=in[i-off];out[i]=v;}}
__global__ void shift_exclusive(const float*in,float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)out[i]=i?in[i-1]:0.0f;}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}
std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}

BenchmarkResult run_scan(const ScanOptions&o,const std::string&impl){
  if(o.size==0||o.block_size<=0||o.block_size>1024)throw std::invalid_argument("scan requires size>0 and block size 1..1024");
  if(impl!="naive"&&impl!="cub")throw std::invalid_argument("scan --impl must be naive or cub");
  std::vector<float>in(o.size),ref(o.size),out(o.size);std::mt19937 rng(1);std::uniform_real_distribution<float>d(0.f,0.01f);for(auto&x:in)x=d(rng);
  CpuTimer ct;ct.start();if(o.inclusive)cpu::inclusive_scan(in.data(),ref.data(),o.size);else cpu::exclusive_scan(in.data(),ref.data(),o.size);const double cpu_ms=ct.stop_ms();
  DeviceBuffer<float>di(o.size),da(o.size),db(o.size);CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(di.get(),in.data(),o.size*sizeof(float),cudaMemcpyHostToDevice));const double h2d=t.stop_ms();
  const int grid=static_cast<int>((o.size+o.block_size-1)/o.block_size);double kernel=0.0;float*result_ptr=nullptr;
  if(impl=="cub"){
    std::size_t temp_bytes=0;
    if(o.inclusive)cub::DeviceScan::InclusiveSum(nullptr,temp_bytes,di.get(),da.get(),o.size);else cub::DeviceScan::ExclusiveSum(nullptr,temp_bytes,di.get(),da.get(),o.size);
    DeviceBuffer<std::byte>temp(temp_bytes);t.start();
    if(o.inclusive)cub::DeviceScan::InclusiveSum(temp.get(),temp_bytes,di.get(),da.get(),o.size);else cub::DeviceScan::ExclusiveSum(temp.get(),temp_bytes,di.get(),da.get(),o.size);
    CUDA_CHECK(cudaGetLastError());kernel=t.stop_ms();result_ptr=da.get();
  }else{
    CUDA_CHECK(cudaMemcpy(da.get(),di.get(),o.size*sizeof(float),cudaMemcpyDeviceToDevice));
    float*src=da.get();float*dst=db.get();t.start();
    for(std::size_t off=1;off<o.size;off<<=1){scan_step<<<grid,o.block_size>>>(src,dst,o.size,off);CUDA_CHECK(cudaGetLastError());std::swap(src,dst);}
    if(o.inclusive){result_ptr=src;}else{shift_exclusive<<<grid,o.block_size>>>(src,dst,o.size);CUDA_CHECK(cudaGetLastError());result_ptr=dst;}
    kernel=t.stop_ms();
  }
  t.start();CUDA_CHECK(cudaMemcpy(out.data(),result_ptr,o.size*sizeof(float),cudaMemcpyDeviceToHost));const double d2h=t.stop_ms();
  BenchmarkResult r;r.algorithm=o.inclusive?"inclusive-scan":"exclusive-scan";r.implementation=impl;r.problem_size=o.size;r.block_size=o.block_size;r.grid_size=grid;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.validation=o.verify?validate_vectors(ref,out,5e-2,5e-4):ValidationResult{true,0,0};r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;
}
} // namespace cudax
