#include "cudax/cuda_utils.hpp"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

namespace cg = cooperative_groups;

namespace cudax {
void run_tensor_core_demo(int iterations);
void run_multi_gpu_demo(std::size_t bytes, int iterations);
void run_driver_api_demo();
namespace {
__global__ void coalesced_kernel(const float*in,float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)out[i]=in[i]*1.0001f;}
__global__ void strided_kernel(const float*in,float*out,std::size_t n,unsigned stride){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){std::size_t j=(i*stride)%n;out[i]=in[j]*1.0001f;}}
__global__ void bank_kernel(float*out,int stride,int repeats){__shared__ float s[32];int lane=threadIdx.x&31;if(threadIdx.x<32)s[threadIdx.x]=static_cast<float>(threadIdx.x+1);__syncthreads();float v=0;for(int r=0;r<repeats;++r)v+=s[(lane*stride)&31];if(static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x<1024)out[static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x]=v;}
__global__ void uniform_branch(float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){bool p=((i/32)&1)==0;float x=static_cast<float>(i&255);out[i]=p?x*1.1f+2.0f:x*0.9f-1.0f;}}
__global__ void divergent_branch(float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){bool p=(i&1)==0;float x=static_cast<float>(i&255);out[i]=p?x*1.1f+2.0f:x*0.9f-1.0f;}}
__global__ void cooperative_reduce(const float*in,float*out,std::size_t n){auto block=cg::this_thread_block();auto tile=cg::tiled_partition<32>(block);std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;float v=i<n?in[i]:0;for(int off=16;off>0;off>>=1)v+=tile.shfl_down(v,off);if(tile.thread_rank()==0)out[(static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x)/32]=v;}
__global__ void occupancy_kernel(float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)out[i]=static_cast<float>(i&255)*1.001f;}
__global__ void register_light_kernel(float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){float a=static_cast<float>(i&31),b=a*1.1f,c=b+2.0f;out[i]=a+b+c;}}
__global__ void register_heavy_kernel(float*out,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){float r[16];r[0]=static_cast<float>(i&31);
#pragma unroll
for(int q=1;q<16;++q)r[q]=r[q-1]*1.0001f+static_cast<float>(q);float s=0;
#pragma unroll
for(int q=0;q<16;++q)s+=r[q];out[i]=s;}}
struct Square { __host__ __device__ float operator()(float x) const { return x*x; } };


void demo_coalescing(std::size_t n,int iterations){n=std::max<std::size_t>(n,1u<<20);std::vector<float>h(n,1);DeviceBuffer<float>di(n),doo(n);CUDA_CHECK(cudaMemcpy(di.get(),h.data(),n*sizeof(float),cudaMemcpyHostToDevice));int block=256,grid=static_cast<int>(std::min<std::size_t>(65535,(n+block-1)/block));CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)coalesced_kernel<<<grid,block>>>(di.get(),doo.get(),n);CUDA_CHECK(cudaGetLastError());double linear=t.stop_ms()/iterations;t.start();for(int i=0;i<iterations;++i)strided_kernel<<<grid,block>>>(di.get(),doo.get(),n,32);CUDA_CHECK(cudaGetLastError());double strided=t.stop_ms()/iterations;std::cout<<"[CUDA-XLab] Coalescing experiment: linear="<<linear<<" ms, stride-32="<<strided<<" ms\n";}
void demo_bank(int iterations){DeviceBuffer<float>out(1024);int block=256,grid=4;for(int stride: {1,2,4,32}){CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)bank_kernel<<<grid,block>>>(out.get(),stride,1024);CUDA_CHECK(cudaGetLastError());double ms=t.stop_ms()/iterations;std::cout<<"[CUDA-XLab] Shared-memory stride "<<stride<<": "<<ms<<" ms\n";}}
void demo_divergence(std::size_t n,int iterations){n=std::max<std::size_t>(n,1u<<20);DeviceBuffer<float>out(n);int block=256,grid=static_cast<int>((n+block-1)/block);CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)uniform_branch<<<grid,block>>>(out.get(),n);CUDA_CHECK(cudaGetLastError());double uniform=t.stop_ms()/iterations;t.start();for(int i=0;i<iterations;++i)divergent_branch<<<grid,block>>>(out.get(),n);CUDA_CHECK(cudaGetLastError());double divergent=t.stop_ms()/iterations;std::cout<<"[CUDA-XLab] Branch experiment: warp-uniform="<<uniform<<" ms, divergent="<<divergent<<" ms\n";}
void demo_cooperative(std::size_t n,int iterations){n=std::max<std::size_t>(n,1024);std::vector<float>h(n,1);DeviceBuffer<float>di(n),doo((n+31)/32);CUDA_CHECK(cudaMemcpy(di.get(),h.data(),n*sizeof(float),cudaMemcpyHostToDevice));int block=256,grid=static_cast<int>((n+block-1)/block);CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)cooperative_reduce<<<grid,block>>>(di.get(),doo.get(),n);CUDA_CHECK(cudaGetLastError());double ms=t.stop_ms()/iterations;std::cout<<"[CUDA-XLab] Cooperative Groups tiled-partition reduction: "<<ms<<" ms\n";}
void demo_thrust(std::size_t n,int iterations){n=std::max<std::size_t>(n,1u<<20);thrust::device_vector<float>v(n,1.25f),tmp(n);CudaEventTimer t;t.start();for(int i=0;i<iterations;++i){thrust::transform(thrust::device,v.begin(),v.end(),tmp.begin(),Square{});thrust::exclusive_scan(thrust::device,tmp.begin(),tmp.end(),v.begin());volatile float sum=thrust::reduce(thrust::device,tmp.begin(),tmp.end(),0.0f);(void)sum;}double ms=t.stop_ms()/iterations;thrust::device_vector<int>keys(std::min<std::size_t>(n,1u<<20));thrust::sort(thrust::device,keys.begin(),keys.end());CUDA_CHECK(cudaDeviceSynchronize());std::cout<<"[CUDA-XLab] Thrust transform+scan+reduce: "<<ms<<" ms/iteration; sort executed separately\n";}
void demo_occupancy(std::size_t n,int iterations){n=std::max<std::size_t>(n,1u<<20);int dev=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&dev));CUDA_CHECK(cudaGetDeviceProperties(&p,dev));DeviceBuffer<float>out(n);cudaFuncAttributes light{},heavy{};CUDA_CHECK(cudaFuncGetAttributes(&light,register_light_kernel));CUDA_CHECK(cudaFuncGetAttributes(&heavy,register_heavy_kernel));std::cout<<"[CUDA-XLab] Register usage: light="<<light.numRegs<<" regs/thread, heavy="<<heavy.numRegs<<" regs/thread\n";for(int block:{64,128,256,512,1024}){for(std::size_t sh:{std::size_t{0},std::size_t{16*1024}}){int active=0;CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,occupancy_kernel,block,sh));double occ=static_cast<double>(active*block)/p.maxThreadsPerMultiProcessor;int grid=static_cast<int>(std::min<std::size_t>(65535,(n+block-1)/block));CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)occupancy_kernel<<<grid,block,sh>>>(out.get(),n);CUDA_CHECK(cudaGetLastError());double ms=t.stop_ms()/iterations;std::cout<<"[CUDA-XLab] occupancy block="<<block<<" shared="<<sh/1024<<" KiB theoretical="<<occ*100.0<<"% time="<<ms<<" ms\n";}}}
}

bool try_run_extra_demo(const std::string&name,std::size_t size,int iterations){if(name=="coalescing")demo_coalescing(size,iterations);else if(name=="bank-conflicts")demo_bank(iterations);else if(name=="divergence")demo_divergence(size,iterations);else if(name=="cooperative")demo_cooperative(size,iterations);else if(name=="thrust")demo_thrust(size,iterations);else if(name=="tensor-cores")run_tensor_core_demo(iterations);else if(name=="multi-gpu")run_multi_gpu_demo(size,iterations);else if(name=="occupancy")demo_occupancy(size,iterations);else if(name=="driver-api")run_driver_api_demo();else return false;return true;}
} // namespace cudax
