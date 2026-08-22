#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cuda_runtime.h>

#include <random>
#include <vector>
#include <stdexcept>

namespace cudax {
namespace {
__global__ void matrix_add_kernel(const float*a,const float*b,float*c,int rows,int cols){int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x<cols&&y<rows){std::size_t i=static_cast<std::size_t>(y)*cols+x;c[i]=a[i]+b[i];}}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}
BenchmarkResult run_matrix_add(int rows,int cols,int bx,int by,int iterations){if(rows<=0||cols<=0||bx<=0||by<=0||bx*by>1024||iterations<=0)throw std::invalid_argument("invalid matrix-add dimensions/block/iterations");const std::size_t n=static_cast<std::size_t>(rows)*cols;std::vector<float>a(n),b(n),ref(n),out(n);std::mt19937 rng(21);std::uniform_real_distribution<float>d(-1,1);for(std::size_t i=0;i<n;++i){a[i]=d(rng);b[i]=d(rng);}CpuTimer ct;ct.start();cpu::matrix_add(a.data(),b.data(),ref.data(),rows,cols);double cpu_ms=ct.stop_ms();DeviceBuffer<float>da(n),db(n),dc(n);CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(da.get(),a.data(),n*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(db.get(),b.data(),n*sizeof(float),cudaMemcpyHostToDevice));double h2d=t.stop_ms();dim3 block(bx,by),grid((cols+bx-1)/bx,(rows+by-1)/by);matrix_add_kernel<<<grid,block>>>(da.get(),db.get(),dc.get(),rows,cols);CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());t.start();for(int i=0;i<iterations;++i)matrix_add_kernel<<<grid,block>>>(da.get(),db.get(),dc.get(),rows,cols);CUDA_CHECK(cudaGetLastError());double kernel=t.stop_ms()/iterations;t.start();CUDA_CHECK(cudaMemcpy(out.data(),dc.get(),n*sizeof(float),cudaMemcpyDeviceToHost));double d2h=t.stop_ms();BenchmarkResult r;r.algorithm="matrix-add";r.implementation="2d-grid";r.problem_size=n;r.block_size=bx*by;r.grid_size=static_cast<std::uint64_t>(grid.x)*grid.y;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.effective_bandwidth_gbps=kernel?(3.0*n*sizeof(float))/(kernel*1e6):0;r.validation=validate_vectors(ref,out,1e-6,1e-6);r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;}
} // namespace cudax
