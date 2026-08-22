#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {

__global__ void reduce_interleaved_kernel(const float* in, float* partial, std::size_t n) {
  extern __shared__ float smem[];
  const unsigned tid=threadIdx.x;
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+tid;
  smem[tid]=i<n?in[i]:0.0f;
  __syncthreads();
  for(unsigned stride=1;stride<blockDim.x;stride<<=1){
    if((tid%(2*stride))==0 && tid+stride<blockDim.x) smem[tid]+=smem[tid+stride];
    __syncthreads();
  }
  if(tid==0) partial[blockIdx.x]=smem[0];
}

__global__ void reduce_sequential_kernel(const float* in, float* partial, std::size_t n) {
  extern __shared__ float smem[];
  const unsigned tid=threadIdx.x;
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+tid;
  smem[tid]=i<n?in[i]:0.0f;
  __syncthreads();
  for(unsigned stride=blockDim.x/2;stride>0;stride>>=1){
    if(tid<stride) smem[tid]+=smem[tid+stride];
    __syncthreads();
  }
  if(tid==0) partial[blockIdx.x]=smem[0];
}

__global__ void reduce_first_add_kernel(const float* in, float* partial, std::size_t n) {
  extern __shared__ float smem[];
  const unsigned tid=threadIdx.x;
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*(blockDim.x*2ull)+tid;
  float v=0.0f;
  if(i<n) v+=in[i];
  if(i+blockDim.x<n) v+=in[i+blockDim.x];
  smem[tid]=v;
  __syncthreads();
  for(unsigned stride=blockDim.x/2;stride>0;stride>>=1){
    if(tid<stride) smem[tid]+=smem[tid+stride];
    __syncthreads();
  }
  if(tid==0) partial[blockIdx.x]=smem[0];
}

__global__ void reduce_warp_kernel(const float* in, float* partial, std::size_t n) {
  extern __shared__ float smem[];
  const unsigned tid=threadIdx.x;
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*(blockDim.x*2ull)+tid;
  float v=0.0f;
  if(i<n) v+=in[i];
  if(i+blockDim.x<n) v+=in[i+blockDim.x];
  smem[tid]=v;
  __syncthreads();
  for(unsigned stride=blockDim.x/2;stride>32;stride>>=1){if(tid<stride)smem[tid]+=smem[tid+stride];__syncthreads();}
  if(tid<32){
    v=smem[tid];
    if(blockDim.x>=64) v+=smem[tid+32];
    for(int off=16;off>0;off>>=1) v+=__shfl_down_sync(0xffffffffu,v,off);
    if(tid==0) partial[blockIdx.x]=v;
  }
}

__inline__ __device__ float warp_reduce(float v) {
  for(int offset=warpSize/2;offset>0;offset>>=1) v+=__shfl_down_sync(0xffffffffu,v,offset);
  return v;
}

__global__ void reduce_shuffle_kernel(const float* in, float* partial, std::size_t n) {
  float sum=0.0f;
  for(std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
      i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) sum+=in[i];
  sum=warp_reduce(sum);
  __shared__ float warp_sums[32];
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  if(lane==0) warp_sums[warp]=sum;
  __syncthreads();
  if(warp==0){
    float v=lane<(blockDim.x+31)/32?warp_sums[lane]:0.0f;
    v=warp_reduce(v);
    if(lane==0) partial[blockIdx.x]=v;
  }
}

std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}
std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}

BenchmarkResult run_reduction(const ReductionOptions& o,const std::string& impl){
  if(o.size==0||o.block_size<32||o.block_size>1024||(o.block_size&(o.block_size-1))!=0||o.iterations<=0)
    throw std::invalid_argument("reduction requires size>0, iterations>0 and power-of-two block size 32..1024");
  std::vector<float>h(o.size);std::mt19937 rng(13);std::uniform_real_distribution<float>dist(-1.f,1.f);for(auto&x:h)x=dist(rng);
  CpuTimer ct;ct.start();const double ref=cpu::reduce_sum(h.data(),h.size());const double cpu_ms=ct.stop_ms();
  const bool one_load=(impl=="interleaved"||impl=="sequential"||impl=="shared");
  const bool two_load=(impl=="first-add"||impl=="warp");
  if(!(one_load||two_load||impl=="shuffle")) throw std::invalid_argument("reduction --impl must be interleaved, sequential, shared, first-add, warp, or shuffle");
  int grid=0;
  if(one_load) grid=static_cast<int>((o.size+o.block_size-1)/o.block_size);
  else if(two_load) grid=static_cast<int>((o.size+2ull*o.block_size-1)/(2ull*o.block_size));
  else grid=static_cast<int>(std::min<std::size_t>(4096,(o.size+o.block_size-1)/o.block_size));
  DeviceBuffer<float>d_in(o.size),d_partial(grid);CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(d_in.get(),h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice));const double h2d=t.stop_ms();
  auto launch=[&](){
    const std::size_t sh=o.block_size*sizeof(float);
    if(impl=="interleaved")reduce_interleaved_kernel<<<grid,o.block_size,sh>>>(d_in.get(),d_partial.get(),o.size);
    else if(impl=="sequential"||impl=="shared")reduce_sequential_kernel<<<grid,o.block_size,sh>>>(d_in.get(),d_partial.get(),o.size);
    else if(impl=="first-add")reduce_first_add_kernel<<<grid,o.block_size,sh>>>(d_in.get(),d_partial.get(),o.size);
    else if(impl=="warp")reduce_warp_kernel<<<grid,o.block_size,sh>>>(d_in.get(),d_partial.get(),o.size);
    else reduce_shuffle_kernel<<<grid,o.block_size>>>(d_in.get(),d_partial.get(),o.size);
  };
  launch();CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
  t.start();for(int i=0;i<o.iterations;++i)launch();CUDA_CHECK(cudaGetLastError());const double kernel=t.stop_ms()/o.iterations;
  std::vector<float>partial(grid);t.start();CUDA_CHECK(cudaMemcpy(partial.data(),d_partial.get(),grid*sizeof(float),cudaMemcpyDeviceToHost));const double d2h=t.stop_ms();
  double got=0;for(float x:partial)got+=x;const double abs_err=std::abs(ref-got),rel_err=abs_err/std::max(1.0,std::abs(ref));
  BenchmarkResult r;r.algorithm="reduction";r.implementation=impl;r.problem_size=o.size;r.block_size=o.block_size;r.grid_size=grid;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.effective_bandwidth_gbps=kernel?(o.size*sizeof(float))/(kernel*1e6):0;r.validation={!o.verify||rel_err<2e-5,abs_err,rel_err};r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;
}

} // namespace cudax
