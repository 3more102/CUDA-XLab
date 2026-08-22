#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cuda_runtime.h>

#include <random>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
constexpr int kMaxFilter=49;
__constant__ float c_filter[kMaxFilter];

__global__ void conv_naive(const float*in,float*out,int w,int h,const float*f,int r){int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;int fw=2*r+1;float s=0;for(int fy=-r;fy<=r;++fy){int iy=max(0,min(h-1,y+fy));for(int fx=-r;fx<=r;++fx){int ix=max(0,min(w-1,x+fx));s+=in[static_cast<std::size_t>(iy)*w+ix]*f[(fy+r)*fw+(fx+r)];}}out[static_cast<std::size_t>(y)*w+x]=s;}
__global__ void conv_constant(const float*in,float*out,int w,int h,int r){int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;int fw=2*r+1;float s=0;for(int fy=-r;fy<=r;++fy){int iy=max(0,min(h-1,y+fy));for(int fx=-r;fx<=r;++fx){int ix=max(0,min(w-1,x+fx));s+=in[static_cast<std::size_t>(iy)*w+ix]*c_filter[(fy+r)*fw+(fx+r)];}}out[static_cast<std::size_t>(y)*w+x]=s;}
__global__ void conv_tiled(const float*in,float*out,int w,int h,int r){extern __shared__ float tile[];const int tw=blockDim.x+2*r,th=blockDim.y+2*r;const int threads=blockDim.x*blockDim.y,tid=threadIdx.y*blockDim.x+threadIdx.x;const int origin_x=blockIdx.x*blockDim.x-r,origin_y=blockIdx.y*blockDim.y-r;for(int q=tid;q<tw*th;q+=threads){int tx=q%tw,ty=q/tw;int gx=max(0,min(w-1,origin_x+tx)),gy=max(0,min(h-1,origin_y+ty));tile[q]=in[static_cast<std::size_t>(gy)*w+gx];}__syncthreads();int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;const int fw=2*r+1;float s=0;for(int fy=0;fy<fw;++fy)for(int fx=0;fx<fw;++fx)s+=tile[(threadIdx.y+fy)*tw+(threadIdx.x+fx)]*c_filter[fy*fw+fx];out[static_cast<std::size_t>(y)*w+x]=s;}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}
BenchmarkResult run_convolution(const ConvolutionOptions&o,const std::string&impl){
  if(o.width<=0||o.height<=0||o.radius<1||o.radius>3||o.block_x<=0||o.block_y<=0||o.block_x*o.block_y>1024)throw std::invalid_argument("convolution supports positive dimensions, radius 1..3, and <=1024 threads/block");
  if(impl!="naive"&&impl!="constant"&&impl!="tiled"&&impl!="optimized")throw std::invalid_argument("convolution --impl must be naive, constant, tiled, or optimized");
  const std::size_t n=static_cast<std::size_t>(o.width)*o.height;const int fw=2*o.radius+1;std::vector<float>in(n),ref(n),out(n),filter(fw*fw,1.f/(fw*fw));std::mt19937 rng(3);std::uniform_real_distribution<float>d(0,1);for(auto&x:in)x=d(rng);
  CpuTimer ct;ct.start();cpu::convolution2d(in.data(),ref.data(),o.width,o.height,filter.data(),o.radius);const double cpu_ms=ct.stop_ms();
  DeviceBuffer<float>di(n),doo(n),df(filter.size());CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(di.get(),in.data(),n*sizeof(float),cudaMemcpyHostToDevice));if(impl=="naive")CUDA_CHECK(cudaMemcpy(df.get(),filter.data(),filter.size()*sizeof(float),cudaMemcpyHostToDevice));else CUDA_CHECK(cudaMemcpyToSymbol(c_filter,filter.data(),filter.size()*sizeof(float)));const double h2d=t.stop_ms();
  dim3 block(o.block_x,o.block_y),grid((o.width+block.x-1)/block.x,(o.height+block.y-1)/block.y);t.start();
  if(impl=="naive")conv_naive<<<grid,block>>>(di.get(),doo.get(),o.width,o.height,df.get(),o.radius);
  else if(impl=="constant")conv_constant<<<grid,block>>>(di.get(),doo.get(),o.width,o.height,o.radius);
  else{const std::size_t sh=static_cast<std::size_t>(o.block_x+2*o.radius)*(o.block_y+2*o.radius)*sizeof(float);conv_tiled<<<grid,block,sh>>>(di.get(),doo.get(),o.width,o.height,o.radius);}
  CUDA_CHECK(cudaGetLastError());const double kernel=t.stop_ms();t.start();CUDA_CHECK(cudaMemcpy(out.data(),doo.get(),n*sizeof(float),cudaMemcpyDeviceToHost));const double d2h=t.stop_ms();
  BenchmarkResult r;r.algorithm="convolution2d";r.implementation=impl;r.problem_size=n;r.block_size=o.block_x*o.block_y;r.grid_size=static_cast<std::uint64_t>(grid.x)*grid.y;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.validation=o.verify?validate_vectors(ref,out,1e-4,1e-4):ValidationResult{true,0,0};r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;
}
} // namespace cudax
