#include "cudax/cuda_utils.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace cudax {
void run_multi_gpu_demo(std::size_t bytes,int iterations){
  if(iterations<=0) throw std::invalid_argument("multi-GPU iterations must be positive");
  int count=0;CUDA_CHECK(cudaGetDeviceCount(&count));
  if(count<2){std::cout<<"[CUDA-XLab] Multi-GPU demo skipped: only "<<count<<" CUDA device(s) detected.\n";return;}
  bytes=std::max<std::size_t>(bytes,1u<<20);void*d0=nullptr,*d1=nullptr;
  CUDA_CHECK(cudaSetDevice(0));CUDA_CHECK(cudaMalloc(&d0,bytes));CUDA_CHECK(cudaMemset(d0,0x5a,bytes));
  CUDA_CHECK(cudaSetDevice(1));CUDA_CHECK(cudaMalloc(&d1,bytes));
  int can=0;CUDA_CHECK(cudaDeviceCanAccessPeer(&can,1,0));
  if(can){auto e=cudaDeviceEnablePeerAccess(0,0);if(e!=cudaSuccess&&e!=cudaErrorPeerAccessAlreadyEnabled)CUDA_CHECK(e);}
  double ms=0.0;
  {
    CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)CUDA_CHECK(cudaMemcpyPeer(d1,1,d0,0,bytes));ms=t.stop_ms()/iterations;
  }
  std::cout<<"[CUDA-XLab] GPU0 -> GPU1 peer copy: "<<bytes/(ms*1e6)<<" GB/s effective; peer-access="<<(can?"yes":"no")<<'\n';
  CUDA_CHECK(cudaFree(d1));CUDA_CHECK(cudaSetDevice(0));CUDA_CHECK(cudaFree(d0));
}
} // namespace cudax
