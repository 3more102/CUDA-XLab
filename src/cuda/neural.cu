#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#include <stdexcept>

namespace cudax {
namespace {
void cpu_dense(const float*x,const float*w,const float*b,float*y,int rows,int in,int out,bool relu){for(int r=0;r<rows;++r)for(int j=0;j<out;++j){float s=b[j];for(int k=0;k<in;++k)s+=x[static_cast<std::size_t>(r)*in+k]*w[static_cast<std::size_t>(k)*out+j];y[static_cast<std::size_t>(r)*out+j]=relu?std::max(0.0f,s):s;}}
void cpu_softmax(float*x,int rows,int cols){for(int r=0;r<rows;++r){float*m=x+static_cast<std::size_t>(r)*cols;float mx=*std::max_element(m,m+cols),sum=0;for(int c=0;c<cols;++c){m[c]=std::exp(m[c]-mx);sum+=m[c];}for(int c=0;c<cols;++c)m[c]/=sum;}}
__global__ void dense_kernel(const float*x,const float*w,const float*b,float*y,int rows,int in,int out,bool relu){int j=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y*blockDim.y+threadIdx.y;if(r>=rows||j>=out)return;float s=b[j];for(int k=0;k<in;++k)s+=x[static_cast<std::size_t>(r)*in+k]*w[static_cast<std::size_t>(k)*out+j];y[static_cast<std::size_t>(r)*out+j]=relu?fmaxf(0.0f,s):s;}
__global__ void softmax_kernel(float*x,int rows,int cols){int r=blockIdx.x;if(r>=rows)return;extern __shared__ float sh[];float mx=-CUDART_INF_F;for(int c=threadIdx.x;c<cols;c+=blockDim.x)mx=fmaxf(mx,x[static_cast<std::size_t>(r)*cols+c]);sh[threadIdx.x]=mx;__syncthreads();for(int s=blockDim.x/2;s>0;s>>=1){if(threadIdx.x<s)sh[threadIdx.x]=fmaxf(sh[threadIdx.x],sh[threadIdx.x+s]);__syncthreads();}mx=sh[0];float sum=0;for(int c=threadIdx.x;c<cols;c+=blockDim.x)sum+=expf(x[static_cast<std::size_t>(r)*cols+c]-mx);sh[threadIdx.x]=sum;__syncthreads();for(int s=blockDim.x/2;s>0;s>>=1){if(threadIdx.x<s)sh[threadIdx.x]+=sh[threadIdx.x+s];__syncthreads();}sum=sh[0];for(int c=threadIdx.x;c<cols;c+=blockDim.x)x[static_cast<std::size_t>(r)*cols+c]=expf(x[static_cast<std::size_t>(r)*cols+c]-mx)/sum;}
std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}
BenchmarkResult run_neural(std::size_t batch,int in,int hidden,int out){if(batch==0||in<=0||hidden<=0||out<=0)throw std::invalid_argument("neural dimensions must be positive");std::mt19937 rng(5);std::uniform_real_distribution<float>d(-0.05f,0.05f);std::vector<float>x(batch*in),w1(static_cast<std::size_t>(in)*hidden),b1(hidden),w2(static_cast<std::size_t>(hidden)*out),b2(out),h(batch*hidden),ref(batch*out),gpu(batch*out);for(auto*v:{&x,&w1,&b1,&w2,&b2})for(auto&z:*v)z=d(rng);CpuTimer ct;ct.start();cpu_dense(x.data(),w1.data(),b1.data(),h.data(),batch,in,hidden,true);cpu_dense(h.data(),w2.data(),b2.data(),ref.data(),batch,hidden,out,false);cpu_softmax(ref.data(),batch,out);double cpu_ms=ct.stop_ms();DeviceBuffer<float>dx(x.size()),dw1(w1.size()),db1(b1.size()),dw2(w2.size()),db2(b2.size()),dh(h.size()),dy(gpu.size());CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(dx.get(),x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dw1.get(),w1.data(),w1.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(db1.get(),b1.data(),b1.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dw2.get(),w2.data(),w2.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(db2.get(),b2.data(),b2.size()*sizeof(float),cudaMemcpyHostToDevice));double h2d=t.stop_ms();dim3 b(16,16),g1((hidden+15)/16,(batch+15)/16),g2((out+15)/16,(batch+15)/16);int sm=1;while(sm<out)sm<<=1;sm=std::min(sm,256);t.start();dense_kernel<<<g1,b>>>(dx.get(),dw1.get(),db1.get(),dh.get(),batch,in,hidden,true);dense_kernel<<<g2,b>>>(dh.get(),dw2.get(),db2.get(),dy.get(),batch,hidden,out,false);softmax_kernel<<<batch,sm,sm*sizeof(float)>>>(dy.get(),batch,out);CUDA_CHECK(cudaGetLastError());double kernel=t.stop_ms();t.start();CUDA_CHECK(cudaMemcpy(gpu.data(),dy.get(),gpu.size()*sizeof(float),cudaMemcpyDeviceToHost));double d2h=t.stop_ms();BenchmarkResult r;r.algorithm="neural-inference";r.implementation="custom-dense-relu-softmax";r.problem_size=batch;r.block_size=256;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.validation=validate_vectors(ref,gpu,1e-4,1e-4);r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;}
} // namespace cudax
