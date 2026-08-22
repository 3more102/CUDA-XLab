#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>
#include <stdexcept>

namespace cudax {
namespace {
__global__ void histogram_global(const std::uint8_t* data,std::size_t n,unsigned* bins,int nb){for(std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){const unsigned v=data[i];if(v<static_cast<unsigned>(nb))atomicAdd(&bins[v],1u);}}
__global__ void histogram_shared(const std::uint8_t* data,std::size_t n,unsigned* bins,int nb){extern __shared__ unsigned local[];for(int b=threadIdx.x;b<nb;b+=blockDim.x)local[b]=0;__syncthreads();for(std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){const unsigned v=data[i];if(v<static_cast<unsigned>(nb))atomicAdd(&local[v],1u);}__syncthreads();for(int b=threadIdx.x;b<nb;b+=blockDim.x)atomicAdd(&bins[b],local[b]);}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}
BenchmarkResult run_histogram(const HistogramOptions&o,const std::string&impl){if(o.size==0||o.bins<=0||o.bins>256)throw std::invalid_argument("histogram supports 1..256 bins");std::vector<std::uint8_t>h(o.size);std::mt19937 rng(9);std::uniform_int_distribution<int>d(0,o.bins-1);for(auto&x:h)x=static_cast<std::uint8_t>(d(rng));std::vector<std::uint32_t>ref(o.bins),out(o.bins);CpuTimer ct;ct.start();cpu::histogram_u8(h.data(),h.size(),ref.data(),o.bins);const double cpu_ms=ct.stop_ms();DeviceBuffer<std::uint8_t>di(o.size);DeviceBuffer<unsigned>db(o.bins);CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(di.get(),h.data(),o.size,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemset(db.get(),0,o.bins*sizeof(unsigned)));const double h2d=t.stop_ms();const int grid=std::min<int>(4096,static_cast<int>((o.size+o.block_size-1)/o.block_size));t.start();if(impl=="global")histogram_global<<<grid,o.block_size>>>(di.get(),o.size,db.get(),o.bins);else if(impl=="shared")histogram_shared<<<grid,o.block_size,o.bins*sizeof(unsigned)>>>(di.get(),o.size,db.get(),o.bins);else throw std::invalid_argument("histogram --impl must be global or shared");CUDA_CHECK(cudaGetLastError());const double kernel=t.stop_ms();t.start();CUDA_CHECK(cudaMemcpy(out.data(),db.get(),o.bins*sizeof(unsigned),cudaMemcpyDeviceToHost));const double d2h=t.stop_ms();bool ok=ref==out;BenchmarkResult r;r.algorithm="histogram";r.implementation=impl;r.problem_size=o.size;r.block_size=o.block_size;r.grid_size=grid;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.effective_bandwidth_gbps=kernel?(o.size)/(kernel*1e6):0;r.validation={!o.verify||ok,ok?0.0:1.0,ok?0.0:1.0};r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;}
} // namespace cudax
