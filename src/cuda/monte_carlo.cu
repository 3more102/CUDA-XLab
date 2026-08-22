#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"

#include <curand_kernel.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <algorithm>

namespace cudax {
namespace {
__global__ void mc_pi_kernel(std::uint64_t samples,unsigned long long*hits,unsigned long long seed){const std::uint64_t tid=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;const std::uint64_t stride=static_cast<std::uint64_t>(blockDim.x)*gridDim.x;curandStatePhilox4_32_10_t state;curand_init(seed,tid,0,&state);unsigned long long local=0;for(std::uint64_t i=tid;i<samples;i+=stride){float x=curand_uniform(&state),y=curand_uniform(&state);if(x*x+y*y<=1.0f)++local;}if(local)atomicAdd(hits,local);}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}
BenchmarkResult run_monte_carlo(std::uint64_t samples,int block_size,int iterations){if(samples<1000||block_size<=0||iterations<=0)throw std::invalid_argument("monte-carlo requires samples>=1000 and positive block/iterations");CpuTimer ct;ct.start();std::mt19937_64 rng(12345);std::uniform_real_distribution<double>d(0.0,1.0);std::uint64_t ch=0;for(std::uint64_t i=0;i<samples;++i){double x=d(rng),y=d(rng);if(x*x+y*y<=1.0)++ch;}const double cpu_pi=4.0*ch/samples,const double cpu_ms=ct.stop_ms();DeviceBuffer<unsigned long long>dh(1);const int grid=std::min<int>(65535,static_cast<int>((samples+block_size-1)/block_size));CudaEventTimer t;double kernel=0;unsigned long long hits=0;for(int it=0;it<iterations;++it){CUDA_CHECK(cudaMemset(dh.get(),0,sizeof(hits)));t.start();mc_pi_kernel<<<grid,block_size>>>(samples,dh.get(),12345ull+it);CUDA_CHECK(cudaGetLastError());kernel+=t.stop_ms();}kernel/=iterations;CUDA_CHECK(cudaMemcpy(&hits,dh.get(),sizeof(hits),cudaMemcpyDeviceToHost));const double gpu_pi=4.0*hits/samples;const double pi=3.14159265358979323846,err=std::abs(gpu_pi-pi);std::cout<<"[CUDA-XLab] CPU pi="<<cpu_pi<<" GPU pi="<<gpu_pi<<" |GPU-pi|="<<err<<'\n';BenchmarkResult r;r.algorithm="monte-carlo-pi";r.implementation="cuRAND-Philox";r.problem_size=samples;r.block_size=block_size;r.grid_size=grid;r.kernel_ms=kernel;r.gpu_total_ms=kernel;r.cpu_ms=cpu_ms;r.speedup=kernel?cpu_ms/kernel:0;r.throughput=kernel?samples/(kernel*1e-3):0;const double tol=std::max(0.01,8.0/std::sqrt(static_cast<double>(samples)));r.validation={err<tol,err,err/pi};r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;}
} // namespace cudax
