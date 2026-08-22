#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"

#include <cufft.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
void cufft_check(cufftResult r,const char*what){if(r!=CUFFT_SUCCESS)throw std::runtime_error(std::string(what)+" failed with cuFFT code "+std::to_string(static_cast<int>(r)));}
__global__ void scale_kernel(cufftComplex*x,std::size_t n,float s){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){x[i].x*=s;x[i].y*=s;}}
double max_fft_error(const std::vector<cufftComplex>&a,const std::vector<cufftComplex>&b){double e=0;for(std::size_t i=0;i<a.size();++i){e=std::max(e,std::abs(static_cast<double>(a[i].x-b[i].x)));e=std::max(e,std::abs(static_cast<double>(a[i].y-b[i].y)));}return e;}
}

void run_fft(std::size_t length,int batches,int iterations){
  if(length<2||batches<=0||iterations<=0)throw std::invalid_argument("fft requires length>=2 and positive batches/iterations");
  const std::size_t total=length*static_cast<std::size_t>(batches);std::vector<cufftComplex>h(total),recovered(total);for(std::size_t i=0;i<total;++i){h[i].x=static_cast<float>(static_cast<int>(i%17)-8);h[i].y=static_cast<float>(static_cast<int>(i%5)-2)*0.1f;}
  DeviceBuffer<cufftComplex>din(total),dout(total);CUDA_CHECK(cudaMemcpy(din.get(),h.data(),total*sizeof(cufftComplex),cudaMemcpyHostToDevice));
  cufftHandle plan{};cufft_check(cufftPlan1d(&plan,static_cast<int>(length),CUFFT_C2C,batches),"cufftPlan1d");cufft_check(cufftExecC2C(plan,din.get(),dout.get(),CUFFT_FORWARD),"cufftExecC2C warmup");CUDA_CHECK(cudaDeviceSynchronize());
  CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)cufft_check(cufftExecC2C(plan,din.get(),dout.get(),CUFFT_FORWARD),"cufftExecC2C forward");double ms=t.stop_ms()/iterations;
  cufft_check(cufftExecC2C(plan,dout.get(),din.get(),CUFFT_INVERSE),"cufftExecC2C inverse");int block=256,grid=static_cast<int>((total+block-1)/block);scale_kernel<<<grid,block>>>(din.get(),total,1.0f/static_cast<float>(length));CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaMemcpy(recovered.data(),din.get(),total*sizeof(cufftComplex),cudaMemcpyDeviceToHost));
  std::cout<<"[CUDA-XLab] cuFFT C2C length="<<length<<" batches="<<batches<<" forward="<<ms<<" ms/iteration; round-trip max error="<<max_fft_error(h,recovered)<<'\n';cufftDestroy(plan);
}

void run_fft2d(int width,int height,int iterations){
  if(width<2||height<2||iterations<=0)throw std::invalid_argument("fft2d requires width/height>=2 and positive iterations");const std::size_t total=static_cast<std::size_t>(width)*height;std::vector<cufftComplex>h(total),recovered(total);for(std::size_t i=0;i<total;++i){h[i].x=static_cast<float>(static_cast<int>(i%23)-11);h[i].y=0;}
  DeviceBuffer<cufftComplex>din(total),dout(total);CUDA_CHECK(cudaMemcpy(din.get(),h.data(),total*sizeof(cufftComplex),cudaMemcpyHostToDevice));cufftHandle plan{};cufft_check(cufftPlan2d(&plan,height,width,CUFFT_C2C),"cufftPlan2d");cufft_check(cufftExecC2C(plan,din.get(),dout.get(),CUFFT_FORWARD),"cufftExecC2C 2D warmup");CUDA_CHECK(cudaDeviceSynchronize());
  CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)cufft_check(cufftExecC2C(plan,din.get(),dout.get(),CUFFT_FORWARD),"cufftExecC2C 2D forward");double ms=t.stop_ms()/iterations;
  cufft_check(cufftExecC2C(plan,dout.get(),din.get(),CUFFT_INVERSE),"cufftExecC2C 2D inverse");int block=256,grid=static_cast<int>((total+block-1)/block);scale_kernel<<<grid,block>>>(din.get(),total,1.0f/static_cast<float>(total));CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaMemcpy(recovered.data(),din.get(),total*sizeof(cufftComplex),cudaMemcpyDeviceToHost));
  std::cout<<"[CUDA-XLab] cuFFT 2D C2C "<<width<<'x'<<height<<": "<<ms<<" ms/iteration; round-trip max error="<<max_fft_error(h,recovered)<<'\n';cufftDestroy(plan);
}

} // namespace cudax
