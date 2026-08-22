#include "cudax/cuda_utils.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace wmma = nvcuda::wmma;
namespace {

void cublas_check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " failed with cuBLAS status " + std::to_string(static_cast<int>(s)));
}

__global__ void wmma_gemm_16(const half* a, const half* b, float* c) {
#if __CUDA_ARCH__ >= 700
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bf;
  wmma::fragment<wmma::accumulator,16,16,16,float> cf;
  wmma::fill_fragment(cf,0.0f);
  wmma::load_matrix_sync(af,a,16);
  wmma::load_matrix_sync(bf,b,16);
  wmma::mma_sync(cf,af,bf,cf);
  wmma::store_matrix_sync(c,cf,16,wmma::mem_row_major);
#endif
}

double max_error_16(const std::vector<float>& c) {
  double e=0.0;
  for(float v:c) e=std::max(e,std::abs(static_cast<double>(v)-16.0));
  return e;
}

}

void run_tensor_core_demo(int iterations) {
  if(iterations<=0) throw std::invalid_argument("tensor-core iterations must be positive");
  int dev=0; cudaDeviceProp p{}; CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaGetDeviceProperties(&p,dev));
  if(p.major<7) {
    std::cout<<"[CUDA-XLab] Tensor Core demo skipped: compute capability "<<p.major<<'.'<<p.minor<<" lacks WMMA FP16 support.\n";
    return;
  }

  // FP16 WMMA path.
  std::vector<half> ah(256),bh(256); std::vector<float> out(256);
  for(int i=0;i<256;++i){ah[i]=__float2half(1.0f);bh[i]=__float2half(1.0f);}
  DeviceBuffer<half> da(256),db(256); DeviceBuffer<float> dc(256);
  CUDA_CHECK(cudaMemcpy(da.get(),ah.data(),ah.size()*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db.get(),bh.data(),bh.size()*sizeof(half),cudaMemcpyHostToDevice));
  CudaEventTimer t; t.start();
  for(int i=0;i<iterations;++i) wmma_gemm_16<<<1,32>>>(da.get(),db.get(),dc.get());
  CUDA_CHECK(cudaGetLastError());
  const double fp16_ms=t.stop_ms()/iterations;
  CUDA_CHECK(cudaMemcpy(out.data(),dc.get(),out.size()*sizeof(float),cudaMemcpyDeviceToHost));
  std::cout<<"[CUDA-XLab] WMMA FP16 16x16x16: "<<fp16_ms<<" ms/iteration; max error="<<max_error_16(out)<<'\n';

  if(p.major<8) {
    std::cout<<"[CUDA-XLab] TF32/BF16 demo skipped: compute capability "<<p.major<<'.'<<p.minor<<" is pre-Ampere.\n";
    return;
  }

  cublasHandle_t handle{}; cublas_check(cublasCreate(&handle),"cublasCreate");
  const float alpha=1.0f,beta=0.0f;

  // TF32 fast-compute path on Ampere-or-newer.
  std::vector<float> af32(256,1.0f),bf32(256,1.0f);
  DeviceBuffer<float> daf32(256),dbf32(256),dcf32(256);
  CUDA_CHECK(cudaMemcpy(daf32.get(),af32.data(),af32.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbf32.get(),bf32.data(),bf32.size()*sizeof(float),cudaMemcpyHostToDevice));
  auto tf32_launch=[&](){cublas_check(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,16,16,16,&alpha,
    daf32.get(),CUDA_R_32F,16,dbf32.get(),CUDA_R_32F,16,&beta,dcf32.get(),CUDA_R_32F,16,
    CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT_TENSOR_OP),"cublasGemmEx TF32");};
  tf32_launch(); CUDA_CHECK(cudaDeviceSynchronize()); t.start(); for(int i=0;i<iterations;++i)tf32_launch(); const double tf32_ms=t.stop_ms()/iterations;
  CUDA_CHECK(cudaMemcpy(out.data(),dcf32.get(),out.size()*sizeof(float),cudaMemcpyDeviceToHost));
  std::cout<<"[CUDA-XLab] cuBLAS TF32 16x16x16: "<<tf32_ms<<" ms/iteration; max error="<<max_error_16(out)<<'\n';

  // BF16 input / FP32 accumulation path on Ampere-or-newer.
  std::vector<__nv_bfloat16> abf(256),bbf(256);
  for(int i=0;i<256;++i){abf[i]=__float2bfloat16(1.0f);bbf[i]=__float2bfloat16(1.0f);}
  DeviceBuffer<__nv_bfloat16> dabf(256),dbbf(256); DeviceBuffer<float> dcbf(256);
  CUDA_CHECK(cudaMemcpy(dabf.get(),abf.data(),abf.size()*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbbf.get(),bbf.data(),bbf.size()*sizeof(__nv_bfloat16),cudaMemcpyHostToDevice));
  auto bf16_launch=[&](){cublas_check(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,16,16,16,&alpha,
    dabf.get(),CUDA_R_16BF,16,dbbf.get(),CUDA_R_16BF,16,&beta,dcbf.get(),CUDA_R_32F,16,
    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP),"cublasGemmEx BF16");};
  bf16_launch(); CUDA_CHECK(cudaDeviceSynchronize()); t.start(); for(int i=0;i<iterations;++i)bf16_launch(); const double bf16_ms=t.stop_ms()/iterations;
  CUDA_CHECK(cudaMemcpy(out.data(),dcbf.get(),out.size()*sizeof(float),cudaMemcpyDeviceToHost));
  std::cout<<"[CUDA-XLab] cuBLAS BF16->FP32 16x16x16: "<<bf16_ms<<" ms/iteration; max error="<<max_error_16(out)<<'\n';

  cublasDestroy(handle);
}

} // namespace cudax
