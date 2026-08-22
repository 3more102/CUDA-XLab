#include "cudax/backend.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/cuda_utils.hpp"
#include "cudax/timer.hpp"
#include "cudax/validation.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

namespace cudax {
namespace {
__global__ void vector_add_kernel(const float* a, const float* b, float* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

std::string current_gpu_name() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  return p.name;
}

std::string runtime_version() {
  int v = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&v));
  return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

struct StreamEvents {
  cudaEvent_t h2d_start{}, h2d_stop{}, kernel_start{}, kernel_stop{}, d2h_start{}, d2h_stop{}, done{};
};

void create_events(StreamEvents& e) {
  CUDA_CHECK(cudaEventCreate(&e.h2d_start)); CUDA_CHECK(cudaEventCreate(&e.h2d_stop));
  CUDA_CHECK(cudaEventCreate(&e.kernel_start)); CUDA_CHECK(cudaEventCreate(&e.kernel_stop));
  CUDA_CHECK(cudaEventCreate(&e.d2h_start)); CUDA_CHECK(cudaEventCreate(&e.d2h_stop));
  CUDA_CHECK(cudaEventCreateWithFlags(&e.done, cudaEventDisableTiming));
}
void destroy_events(StreamEvents& e) noexcept {
  if(e.h2d_start) cudaEventDestroy(e.h2d_start); if(e.h2d_stop) cudaEventDestroy(e.h2d_stop);
  if(e.kernel_start) cudaEventDestroy(e.kernel_start); if(e.kernel_stop) cudaEventDestroy(e.kernel_stop);
  if(e.d2h_start) cudaEventDestroy(e.d2h_start); if(e.d2h_stop) cudaEventDestroy(e.d2h_stop);
  if(e.done) cudaEventDestroy(e.done);
}
}

BenchmarkResult run_vector_add(const VectorAddOptions& o) {
  if (o.size == 0 || o.block_size <= 0 || o.block_size > 1024 || o.iterations <= 0 || o.streams <= 0)
    throw std::invalid_argument("vector-add options must be positive; block-size must be <= 1024");

  std::vector<float> a(o.size), b(o.size), cpu_out(o.size), gpu_out(o.size);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (std::size_t i = 0; i < o.size; ++i) { a[i] = dist(rng); b[i] = dist(rng); }

  CpuTimer cpu_timer;
  cpu_timer.start();
  cpu::vector_add(a.data(), b.data(), cpu_out.data(), o.size);
  const double cpu_ms = cpu_timer.stop_ms();

  DeviceBuffer<float> da(o.size), db(o.size), dc(o.size);
  double h2d_ms=0.0, kernel_ms=0.0, d2h_ms=0.0, gpu_total_ms=0.0;
  const int full_grid = static_cast<int>((o.size + o.block_size - 1) / o.block_size);

  if (o.streams == 1) {
    CudaEventTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(da.get(), a.data(), o.size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.get(), b.data(), o.size * sizeof(float), cudaMemcpyHostToDevice));
    h2d_ms = timer.stop_ms();

    vector_add_kernel<<<full_grid, o.block_size>>>(da.get(), db.get(), dc.get(), o.size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    timer.start();
    for (int it = 0; it < o.iterations; ++it)
      vector_add_kernel<<<full_grid, o.block_size>>>(da.get(), db.get(), dc.get(), o.size);
    CUDA_CHECK(cudaGetLastError());
    kernel_ms = timer.stop_ms() / o.iterations;

    timer.start();
    CUDA_CHECK(cudaMemcpy(gpu_out.data(), dc.get(), o.size * sizeof(float), cudaMemcpyDeviceToHost));
    d2h_ms = timer.stop_ms();
    gpu_total_ms = h2d_ms + kernel_ms + d2h_ms;
  } else {
    const int stream_count = static_cast<int>(std::min<std::size_t>(o.streams, o.size));
    const std::size_t bytes = o.size * sizeof(float);
    float *pa=nullptr,*pb=nullptr,*pc=nullptr;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pa), bytes));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pb), bytes));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pc), bytes));
    std::copy(a.begin(),a.end(),pa); std::copy(b.begin(),b.end(),pb);

    std::vector<cudaStream_t> streams(stream_count, nullptr);
    std::vector<StreamEvents> ev(stream_count);
    cudaStream_t control{};
    cudaEvent_t total_start{}, total_stop{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&control,cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&total_start)); CUDA_CHECK(cudaEventCreate(&total_stop));
    for(int s=0;s<stream_count;++s){CUDA_CHECK(cudaStreamCreateWithFlags(&streams[s],cudaStreamNonBlocking));create_events(ev[s]);}

    const std::size_t base=o.size/static_cast<std::size_t>(stream_count);
    const std::size_t rem=o.size%static_cast<std::size_t>(stream_count);
    double h2d_acc=0,kernel_acc=0,d2h_acc=0,total_acc=0;
    for(int it=-1;it<o.iterations;++it){
      CUDA_CHECK(cudaEventRecord(total_start,control));
      for(int s=0;s<stream_count;++s){
        const std::size_t off=static_cast<std::size_t>(s)*base+std::min<std::size_t>(s,rem);
        const std::size_t len=base+(static_cast<std::size_t>(s)<rem?1u:0u);const int grid=static_cast<int>((len+o.block_size-1)/o.block_size);
        CUDA_CHECK(cudaStreamWaitEvent(streams[s],total_start,0));
        CUDA_CHECK(cudaEventRecord(ev[s].h2d_start,streams[s]));
        CUDA_CHECK(cudaMemcpyAsync(da.get()+off,pa+off,len*sizeof(float),cudaMemcpyHostToDevice,streams[s]));
        CUDA_CHECK(cudaMemcpyAsync(db.get()+off,pb+off,len*sizeof(float),cudaMemcpyHostToDevice,streams[s]));
        CUDA_CHECK(cudaEventRecord(ev[s].h2d_stop,streams[s]));
        CUDA_CHECK(cudaEventRecord(ev[s].kernel_start,streams[s]));
        vector_add_kernel<<<grid,o.block_size,0,streams[s]>>>(da.get()+off,db.get()+off,dc.get()+off,len);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev[s].kernel_stop,streams[s]));
        CUDA_CHECK(cudaEventRecord(ev[s].d2h_start,streams[s]));
        CUDA_CHECK(cudaMemcpyAsync(pc+off,dc.get()+off,len*sizeof(float),cudaMemcpyDeviceToHost,streams[s]));
        CUDA_CHECK(cudaEventRecord(ev[s].d2h_stop,streams[s]));
        CUDA_CHECK(cudaEventRecord(ev[s].done,streams[s]));
      }
      for(int s=0;s<stream_count;++s)CUDA_CHECK(cudaStreamWaitEvent(control,ev[s].done,0));
      CUDA_CHECK(cudaEventRecord(total_stop,control)); CUDA_CHECK(cudaEventSynchronize(total_stop));
      if(it>=0){
        float total=0;CUDA_CHECK(cudaEventElapsedTime(&total,total_start,total_stop));total_acc+=total;
        double hm=0,km=0,dm=0;
        for(int s=0;s<stream_count;++s){float x=0;CUDA_CHECK(cudaEventElapsedTime(&x,ev[s].h2d_start,ev[s].h2d_stop));hm=std::max(hm,static_cast<double>(x));CUDA_CHECK(cudaEventElapsedTime(&x,ev[s].kernel_start,ev[s].kernel_stop));km=std::max(km,static_cast<double>(x));CUDA_CHECK(cudaEventElapsedTime(&x,ev[s].d2h_start,ev[s].d2h_stop));dm=std::max(dm,static_cast<double>(x));}
        h2d_acc+=hm;kernel_acc+=km;d2h_acc+=dm;
      }
    }
    h2d_ms=h2d_acc/o.iterations;kernel_ms=kernel_acc/o.iterations;d2h_ms=d2h_acc/o.iterations;gpu_total_ms=total_acc/o.iterations;
    std::copy(pc,pc+o.size,gpu_out.begin());
    for(int s=0;s<stream_count;++s){destroy_events(ev[s]);cudaStreamDestroy(streams[s]);}
    cudaEventDestroy(total_start);cudaEventDestroy(total_stop);cudaStreamDestroy(control);cudaFreeHost(pa);cudaFreeHost(pb);cudaFreeHost(pc);
  }

  BenchmarkResult r;
  r.algorithm = "vector-add";
  r.implementation = o.streams == 1 ? "cuda" : "cuda-streams-" + std::to_string(o.streams);
  r.problem_size = o.size;
  r.block_size = o.block_size;
  r.grid_size = full_grid;
  r.h2d_ms = h2d_ms;
  r.kernel_ms = kernel_ms;
  r.d2h_ms = d2h_ms;
  r.gpu_total_ms = gpu_total_ms;
  r.cpu_ms = cpu_ms;
  r.speedup = r.gpu_total_ms > 0 ? cpu_ms / r.gpu_total_ms : 0.0;
  r.effective_bandwidth_gbps = kernel_ms > 0 ? (3.0 * o.size * sizeof(float)) / (kernel_ms * 1e6) : 0.0;
  r.validation = o.verify ? validate_vectors(cpu_out, gpu_out, 1e-6, 1e-6) : ValidationResult{true,0,0};
  r.gpu_name = current_gpu_name();
  r.cuda_version = runtime_version();
  return r;
}

} // namespace cudax
