#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>
#include <stdexcept>

namespace cudax {
bool try_run_extra_demo(const std::string& name, std::size_t size, int iterations);
namespace {

__global__ void saxpy_kernel(float* y, const float* x, float a, std::size_t n) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
       i < n; i += static_cast<std::size_t>(blockDim.x)*gridDim.x) y[i] = a*x[i] + y[i];
}

__global__ void warp_demo_kernel(const unsigned* in, unsigned* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
  unsigned v = i < n ? in[i] : 0u;
  const unsigned active = __ballot_sync(0xffffffffu, v & 1u);
  unsigned sum = v;
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0 && i < n) out[i/32] = sum ^ active;
}

__global__ void atomic_demo_kernel(unsigned* counter, std::size_t n) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
       i < n; i += static_cast<std::size_t>(blockDim.x)*gridDim.x) atomicAdd(counter, 1u);
}
__global__ void atomic_family_kernel(int* maxv,int* minv,unsigned* cas_counter,std::size_t n){
  for(std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){
    const int v=static_cast<int>(i&0x7fff);atomicMax(maxv,v);atomicMin(minv,v);
    unsigned old=*cas_counter,assumed;do{assumed=old;old=atomicCAS(cas_counter,assumed,assumed+1);}while(old!=assumed);
  }
}

void demo_streams(std::size_t n, int iterations) {
  if (n < 1024) n = 1024;
  constexpr int stream_count = 4;
  const std::size_t bytes = n*sizeof(float);
  float *hx=nullptr,*hy=nullptr;
  CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&hx),bytes));
  CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&hy),bytes));
  std::fill(hx,hx+n,2.0f);std::fill(hy,hy+n,1.0f);
  DeviceBuffer<float> dx(n),dy(n);
  cudaStream_t streams[stream_count]{};for(auto&s:streams)CUDA_CHECK(cudaStreamCreate(&s));
  const std::size_t chunk=(n+stream_count-1)/stream_count;
  CudaEventTimer timer;timer.start();
  for(int rep=0;rep<iterations;++rep){
    for(int s=0;s<stream_count;++s){const std::size_t off=static_cast<std::size_t>(s)*chunk;if(off>=n)continue;const std::size_t len=std::min(chunk,n-off);CUDA_CHECK(cudaMemcpyAsync(dx.get()+off,hx+off,len*sizeof(float),cudaMemcpyHostToDevice,streams[s]));CUDA_CHECK(cudaMemcpyAsync(dy.get()+off,hy+off,len*sizeof(float),cudaMemcpyHostToDevice,streams[s]));const int block=256,grid=static_cast<int>((len+block-1)/block);saxpy_kernel<<<grid,block,0,streams[s]>>>(dy.get()+off,dx.get()+off,2.0f,len);CUDA_CHECK(cudaMemcpyAsync(hy+off,dy.get()+off,len*sizeof(float),cudaMemcpyDeviceToHost,streams[s]));}
  }
  const double ms=timer.stop_ms()/iterations;
  for(auto&s:streams)CUDA_CHECK(cudaStreamDestroy(s));CUDA_CHECK(cudaFreeHost(hx));CUDA_CHECK(cudaFreeHost(hy));
  std::cout<<"[CUDA-XLab] 4-stream async SAXPY pipeline: "<<ms<<" ms/iteration\n";
}

void demo_unified(std::size_t n,int iterations){int dev=0;CUDA_CHECK(cudaGetDevice(&dev));cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,dev));if(!prop.managedMemory){std::cout<<"[CUDA-XLab] Unified Memory demo skipped: managedMemory=false.\n";return;}float*p=nullptr;CUDA_CHECK(cudaMallocManaged(&p,n*sizeof(float)));for(std::size_t i=0;i<n;++i)p[i]=1.0f;CUDA_CHECK(cudaMemPrefetchAsync(p,n*sizeof(float),dev));CUDA_CHECK(cudaDeviceSynchronize());CudaEventTimer t;t.start();int block=256,grid=static_cast<int>(std::min<std::size_t>(4096,(n+block-1)/block));for(int i=0;i<iterations;++i)saxpy_kernel<<<grid,block>>>(p,p,1.0f,n);CUDA_CHECK(cudaGetLastError());double ms=t.stop_ms()/iterations;CUDA_CHECK(cudaMemPrefetchAsync(p,n*sizeof(float),cudaCpuDeviceId));CUDA_CHECK(cudaDeviceSynchronize());std::cout<<"[CUDA-XLab] Unified Memory + prefetch SAXPY: "<<ms<<" ms/iteration; sample="<<p[0]<<'\n';CUDA_CHECK(cudaFree(p));}

void demo_warp(std::size_t n,int iterations){std::vector<unsigned>h(n,1u);DeviceBuffer<unsigned>di(n),doo((n+31)/32);CUDA_CHECK(cudaMemcpy(di.get(),h.data(),n*sizeof(unsigned),cudaMemcpyHostToDevice));int block=256,grid=static_cast<int>((n+block-1)/block);CudaEventTimer t;t.start();for(int i=0;i<iterations;++i)warp_demo_kernel<<<grid,block>>>(di.get(),doo.get(),n);CUDA_CHECK(cudaGetLastError());double ms=t.stop_ms()/iterations;std::cout<<"[CUDA-XLab] Warp shuffle/ballot demo: "<<ms<<" ms/iteration\n";}

void demo_atomics(std::size_t n,int iterations){DeviceBuffer<unsigned>dc(1);int block=256,grid=std::min<int>(4096,static_cast<int>((n+block-1)/block));CudaEventTimer t;t.start();for(int i=0;i<iterations;++i){CUDA_CHECK(cudaMemset(dc.get(),0,sizeof(unsigned)));atomic_demo_kernel<<<grid,block>>>(dc.get(),n);}CUDA_CHECK(cudaGetLastError());double ms=t.stop_ms()/iterations;unsigned c=0;CUDA_CHECK(cudaMemcpy(&c,dc.get(),sizeof(c),cudaMemcpyDeviceToHost));DeviceBuffer<int>dmax(1),dmin(1);DeviceBuffer<unsigned>dcas(1);int init_max=-2147483647,init_min=2147483647;CUDA_CHECK(cudaMemcpy(dmax.get(),&init_max,sizeof(int),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dmin.get(),&init_min,sizeof(int),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemset(dcas.get(),0,sizeof(unsigned)));atomic_family_kernel<<<grid,block>>>(dmax.get(),dmin.get(),dcas.get(),n);CUDA_CHECK(cudaGetLastError());int maxv=0,minv=0;unsigned cas=0;CUDA_CHECK(cudaMemcpy(&maxv,dmax.get(),sizeof(int),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(&minv,dmin.get(),sizeof(int),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(&cas,dcas.get(),sizeof(unsigned),cudaMemcpyDeviceToHost));std::cout<<"[CUDA-XLab] Contended atomicAdd demo: "<<ms<<" ms/iteration; counter="<<c<<'\n'<<"[CUDA-XLab] atomicMax="<<maxv<<" atomicMin="<<minv<<" atomicCAS-counter="<<cas<<'\n';}

void demo_graphs(std::size_t n,int iterations){DeviceBuffer<float>dx(n),dy(n);CUDA_CHECK(cudaMemset(dx.get(),0,n*sizeof(float)));CUDA_CHECK(cudaMemset(dy.get(),0,n*sizeof(float)));cudaStream_t stream{};CUDA_CHECK(cudaStreamCreate(&stream));const int block=256,grid=static_cast<int>(std::min<std::size_t>(4096,(n+block-1)/block));CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));saxpy_kernel<<<grid,block,0,stream>>>(dy.get(),dx.get(),2.0f,n);cudaGraph_t graph{};CUDA_CHECK(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exec{};CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));CudaEventTimer t;t.start(stream);for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));const double ms=t.stop_ms(stream)/iterations;std::cout<<"[CUDA-XLab] CUDA Graph launch workload: "<<ms<<" ms/iteration\n";CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));CUDA_CHECK(cudaStreamDestroy(stream));}

}

void run_advanced_demo(const std::string& name, std::size_t size, int iterations) {
  if(size==0||iterations<=0)throw std::invalid_argument("advanced demo size/iterations must be positive");
  if(name=="streams")demo_streams(size,iterations);
  else if(name=="unified-memory")demo_unified(size,iterations);
  else if(name=="warp")demo_warp(size,iterations);
  else if(name=="atomics")demo_atomics(size,iterations);
  else if(name=="graphs")demo_graphs(size,iterations);
  else if(!try_run_extra_demo(name,size,iterations)) throw std::invalid_argument("unknown advanced demo: "+name);
}

} // namespace cudax
