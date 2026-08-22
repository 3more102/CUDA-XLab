#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <random>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
__global__ void matmul_naive(const float* a, const float* b, float* c, int m, int n, int k) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= m || col >= n) return;
  float sum = 0.0f;
  for (int p = 0; p < k; ++p) sum += a[static_cast<std::size_t>(row) * k + p] * b[static_cast<std::size_t>(p) * n + col];
  c[static_cast<std::size_t>(row) * n + col] = sum;
}

template<int TILE>
__global__ void matmul_tiled(const float* a, const float* b, float* c, int m, int n, int k) {
  __shared__ float as[TILE][TILE];
  __shared__ float bs[TILE][TILE];
  const int row = blockIdx.y * TILE + threadIdx.y;
  const int col = blockIdx.x * TILE + threadIdx.x;
  float sum = 0.0f;
  for (int base = 0; base < k; base += TILE) {
    as[threadIdx.y][threadIdx.x] = (row < m && base + threadIdx.x < k)
      ? a[static_cast<std::size_t>(row) * k + base + threadIdx.x] : 0.0f;
    bs[threadIdx.y][threadIdx.x] = (base + threadIdx.y < k && col < n)
      ? b[static_cast<std::size_t>(base + threadIdx.y) * n + col] : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < TILE; ++p) sum += as[threadIdx.y][p] * bs[p][threadIdx.x];
    __syncthreads();
  }
  if (row < m && col < n) c[static_cast<std::size_t>(row) * n + col] = sum;
}

void launch_tiled(int tile, dim3 grid, const float* a, const float* b, float* c, int m, int n, int k) {
  if (tile == 8) matmul_tiled<8><<<grid, dim3(8,8)>>>(a,b,c,m,n,k);
  else if (tile == 16) matmul_tiled<16><<<grid, dim3(16,16)>>>(a,b,c,m,n,k);
  else if (tile == 32) matmul_tiled<32><<<grid, dim3(32,32)>>>(a,b,c,m,n,k);
  else throw std::invalid_argument("tiled matmul supports --tile 8, 16, or 32");
}

std::string gpu_name() { int d=0; cudaDeviceProp p{}; CUDA_CHECK(cudaGetDevice(&d)); CUDA_CHECK(cudaGetDeviceProperties(&p,d)); return p.name; }
std::string cuda_ver() { int v=0; CUDA_CHECK(cudaRuntimeGetVersion(&v)); return std::to_string(v/1000)+"."+std::to_string((v%1000)/10); }
}

BenchmarkResult run_matmul(const MatmulOptions& o, const std::string& impl) {
  if (o.m <= 0 || o.n <= 0 || o.k <= 0 || o.iterations <= 0) throw std::invalid_argument("matmul dimensions/iterations must be positive");
  const std::size_t asz = static_cast<std::size_t>(o.m) * o.k;
  const std::size_t bsz = static_cast<std::size_t>(o.k) * o.n;
  const std::size_t csz = static_cast<std::size_t>(o.m) * o.n;
  std::vector<float> a(asz), b(bsz), ref(csz), out(csz);
  std::mt19937 rng(7); std::uniform_real_distribution<float> dist(-0.1f,0.1f);
  for (auto& x:a) x=dist(rng); for (auto& x:b) x=dist(rng);

  CpuTimer ct; ct.start(); cpu::matmul(a.data(),b.data(),ref.data(),o.m,o.n,o.k); const double cpu_ms=ct.stop_ms();
  DeviceBuffer<float> da(asz),db(bsz),dc(csz);
  CudaEventTimer t; t.start();
  CUDA_CHECK(cudaMemcpy(da.get(),a.data(),asz*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db.get(),b.data(),bsz*sizeof(float),cudaMemcpyHostToDevice));
  const double h2d=t.stop_ms();
  const dim3 block(o.tile,o.tile); const dim3 grid((o.n+o.tile-1)/o.tile,(o.m+o.tile-1)/o.tile);

  cublasHandle_t handle{};
  if (impl == "cublas") { if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed"); }
  auto launch = [&]() {
    if (impl == "naive") matmul_naive<<<grid,block>>>(da.get(),db.get(),dc.get(),o.m,o.n,o.k);
    else if (impl == "tiled") launch_tiled(o.tile,grid,da.get(),db.get(),dc.get(),o.m,o.n,o.k);
    else if (impl == "cublas") {
      const float alpha=1.0f,beta=0.0f;
      // Row-major C=A*B using column-major cuBLAS by computing C^T=B^T*A^T.
      if (cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,o.n,o.m,o.k,&alpha,
                      db.get(),o.n,da.get(),o.k,&beta,dc.get(),o.n) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasSgemm failed");
    } else throw std::invalid_argument("matmul --impl must be naive, tiled, or cublas");
  };
  launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
  t.start(); for(int i=0;i<o.iterations;++i) launch(); CUDA_CHECK(cudaGetLastError()); const double kernel=t.stop_ms()/o.iterations;
  if (handle) cublasDestroy(handle);
  t.start(); CUDA_CHECK(cudaMemcpy(out.data(),dc.get(),csz*sizeof(float),cudaMemcpyDeviceToHost)); const double d2h=t.stop_ms();

  BenchmarkResult r; r.algorithm="matmul"; r.implementation=impl; r.problem_size=csz; r.block_size=o.tile*o.tile;
  r.grid_size=static_cast<std::uint64_t>(grid.x)*grid.y; r.h2d_ms=h2d; r.kernel_ms=kernel; r.d2h_ms=d2h;
  r.gpu_total_ms=h2d+kernel+d2h; r.cpu_ms=cpu_ms; r.speedup=r.gpu_total_ms>0?cpu_ms/r.gpu_total_ms:0;
  r.gflops=kernel>0?(2.0*o.m*o.n*o.k)/(kernel*1e6):0; r.validation=o.verify?validate_vectors(ref,out,1e-3,1e-3):ValidationResult{true,0,0};
  r.gpu_name=gpu_name(); r.cuda_version=cuda_ver(); return r;
}

} // namespace cudax
