#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
struct Body { float4 p; float4 v; float4 a; };

void cpu_step(std::vector<Body>&b,float dt){
  const float eps=1e-4f;std::vector<float4>a(b.size());
  for(std::size_t i=0;i<b.size();++i){float ax=0,ay=0,az=0;for(std::size_t j=0;j<b.size();++j){float dx=b[j].p.x-b[i].p.x,dy=b[j].p.y-b[i].p.y,dz=b[j].p.z-b[i].p.z;float r2=dx*dx+dy*dy+dz*dz+eps;float inv=1.0f/std::sqrt(r2*r2*r2);float s=b[j].p.w*inv;ax+=dx*s;ay+=dy*s;az+=dz*s;}a[i]=make_float4(ax,ay,az,0.0f);}
  for(std::size_t i=0;i<b.size();++i){b[i].a=a[i];b[i].v.x+=a[i].x*dt;b[i].v.y+=a[i].y*dt;b[i].v.z+=a[i].z*dt;b[i].p.x+=b[i].v.x*dt;b[i].p.y+=b[i].v.y*dt;b[i].p.z+=b[i].v.z*dt;}
}

__global__ void nbody_accel_global(const Body*b,float4*acc,std::size_t n){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;float4 pi=b[i].p;float ax=0,ay=0,az=0;for(std::size_t j=0;j<n;++j){float4 pj=b[j].p;float dx=pj.x-pi.x,dy=pj.y-pi.y,dz=pj.z-pi.z;float r2=dx*dx+dy*dy+dz*dz+1e-4f;float inv=rsqrtf(r2*r2*r2),s=pj.w*inv;ax+=dx*s;ay+=dy*s;az+=dz*s;}acc[i]=make_float4(ax,ay,az,0.0f);}

__global__ void nbody_accel_tiled(const Body*b,float4*acc,std::size_t n){extern __shared__ float4 tile[];std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;const bool active=i<n;float4 pi=active?b[i].p:make_float4(0,0,0,0);float ax=0,ay=0,az=0;for(std::size_t base=0;base<n;base+=blockDim.x){std::size_t j=base+threadIdx.x;tile[threadIdx.x]=j<n?b[j].p:make_float4(0,0,0,0);__syncthreads();int lim=min(static_cast<int>(blockDim.x),static_cast<int>(n-base));if(active){for(int q=0;q<lim;++q){float dx=tile[q].x-pi.x,dy=tile[q].y-pi.y,dz=tile[q].z-pi.z;float r2=dx*dx+dy*dy+dz*dz+1e-4f;float inv=rsqrtf(r2*r2*r2),s=tile[q].w*inv;ax+=dx*s;ay+=dy*s;az+=dz*s;}}__syncthreads();}if(active)acc[i]=make_float4(ax,ay,az,0.0f);}

__global__ void integrate_kernel(Body*b,const float4*acc,std::size_t n,float dt){std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;Body x=b[i];float4 a=acc[i];x.a=a;x.v.x+=a.x*dt;x.v.y+=a.y*dt;x.v.z+=a.z*dt;x.p.x+=x.v.x*dt;x.p.y+=x.v.y*dt;x.p.z+=x.v.z*dt;b[i]=x;}

std::string gpu_name(){int d=0;cudaDeviceProp p{};CUDA_CHECK(cudaGetDevice(&d));CUDA_CHECK(cudaGetDeviceProperties(&p,d));return p.name;}
std::string cuda_ver(){int v=0;CUDA_CHECK(cudaRuntimeGetVersion(&v));return std::to_string(v/1000)+"."+std::to_string((v%1000)/10);}
}

BenchmarkResult run_nbody(std::size_t n,int steps,int block,const std::string&impl){
  if(n==0||n>20000||steps<=0||block<=0||block>1024)throw std::invalid_argument("nbody requires 1..20000 particles, positive steps, and block<=1024");
  if(impl!="global"&&impl!="tiled")throw std::invalid_argument("nbody --impl must be global or tiled");
  std::vector<Body>initial(n),cpu_b,gpu_b(n);std::mt19937 rng(11);std::uniform_real_distribution<float>d(-1,1);for(auto&x:initial){x.p=make_float4(d(rng),d(rng),d(rng),1.0f/static_cast<float>(n));x.v=make_float4(0,0,0,0);x.a=make_float4(0,0,0,0);}cpu_b=initial;
  CpuTimer ct;ct.start();for(int s=0;s<steps;++s)cpu_step(cpu_b,1e-3f);double cpu_ms=ct.stop_ms();
  DeviceBuffer<Body>db(n);DeviceBuffer<float4>dacc(n);CudaEventTimer t;t.start();CUDA_CHECK(cudaMemcpy(db.get(),initial.data(),n*sizeof(Body),cudaMemcpyHostToDevice));double h2d=t.stop_ms();int grid=static_cast<int>((n+block-1)/block);
  t.start();for(int s=0;s<steps;++s){if(impl=="global")nbody_accel_global<<<grid,block>>>(db.get(),dacc.get(),n);else nbody_accel_tiled<<<grid,block,block*sizeof(float4)>>>(db.get(),dacc.get(),n);integrate_kernel<<<grid,block>>>(db.get(),dacc.get(),n,1e-3f);}CUDA_CHECK(cudaGetLastError());double kernel=t.stop_ms();
  t.start();CUDA_CHECK(cudaMemcpy(gpu_b.data(),db.get(),n*sizeof(Body),cudaMemcpyDeviceToHost));double d2h=t.stop_ms();
  std::vector<float>ref(n*6),out(n*6);for(std::size_t i=0;i<n;++i){ref[6*i]=cpu_b[i].p.x;ref[6*i+1]=cpu_b[i].p.y;ref[6*i+2]=cpu_b[i].p.z;ref[6*i+3]=cpu_b[i].a.x;ref[6*i+4]=cpu_b[i].a.y;ref[6*i+5]=cpu_b[i].a.z;out[6*i]=gpu_b[i].p.x;out[6*i+1]=gpu_b[i].p.y;out[6*i+2]=gpu_b[i].p.z;out[6*i+3]=gpu_b[i].a.x;out[6*i+4]=gpu_b[i].a.y;out[6*i+5]=gpu_b[i].a.z;}
  BenchmarkResult r;r.algorithm="nbody";r.implementation=impl;r.problem_size=n;r.block_size=block;r.grid_size=grid;r.h2d_ms=h2d;r.kernel_ms=kernel;r.d2h_ms=d2h;r.gpu_total_ms=h2d+kernel+d2h;r.cpu_ms=cpu_ms;r.speedup=r.gpu_total_ms?cpu_ms/r.gpu_total_ms:0;r.validation=validate_vectors(ref,out,1e-2,1e-2);r.gpu_name=gpu_name();r.cuda_version=cuda_ver();return r;
}
} // namespace cudax
