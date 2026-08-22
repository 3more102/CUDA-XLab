#include "cudax/backend.hpp"
#include "cudax/cuda_utils.hpp"

#include <cuda_runtime.h>

#include <iomanip>
#include <iostream>
#include <sstream>

namespace cudax {
namespace {
int cores_per_sm(int major,int minor){
  switch((major<<4)+minor){
    case 0x30: case 0x32: case 0x35: case 0x37: return 192;
    case 0x50: case 0x52: case 0x53: return 128;
    case 0x60: return 64;
    case 0x61: case 0x62: return 128;
    case 0x70: case 0x72: case 0x75: return 64;
    case 0x80: return 64;
    case 0x86: case 0x87: case 0x89: return 128;
    case 0x90: case 0xa0: case 0xa1: case 0xa3: case 0xb0: case 0xc0: case 0xc1: return 128;
    default: return 0;
  }
}
}

bool cuda_available() {
  int count = 0;
  const auto st = cudaGetDeviceCount(&count);
  return st == cudaSuccess && count > 0;
}

std::string cuda_unavailable_reason() {
  int count = 0;
  const auto st = cudaGetDeviceCount(&count);
  if (st != cudaSuccess) return cudaGetErrorString(st);
  if (count == 0) return "No CUDA-capable NVIDIA GPU detected.";
  return {};
}

void print_device_info() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  int runtime = 0, driver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));

  std::cout << "[CUDA-XLab] CUDA devices: " << count << '\n'
            << "[CUDA-XLab] Runtime version: " << runtime / 1000 << '.' << (runtime % 1000) / 10 << '\n'
            << "[CUDA-XLab] Driver API version: " << driver / 1000 << '.' << (driver % 1000) / 10 << "\n\n";

  for (int d = 0; d < count; ++d) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, d));
    const double mem_bw = 2.0 * static_cast<double>(p.memoryClockRate) * 1000.0 *
                          (static_cast<double>(p.memoryBusWidth) / 8.0) / 1e9;
    const int cpsm=cores_per_sm(p.major,p.minor);
    std::cout << "Device " << d << ": " << p.name << '\n'
              << "  Compute Capability       : " << p.major << '.' << p.minor << '\n'
              << "  Streaming Multiprocessors: " << p.multiProcessorCount << '\n';
    if(cpsm>0) std::cout << "  FP32 CUDA Cores (derived): " << cpsm*p.multiProcessorCount << " (" << cpsm << "/SM)\n";
    else std::cout << "  FP32 CUDA Cores (derived): unknown for this compute capability\n";
    std::cout
              << "  Global Memory            : " << std::fixed << std::setprecision(2)
              << static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0) << " GiB\n"
              << "  Shared Memory / Block    : " << p.sharedMemPerBlock / 1024.0 << " KiB\n"
              << "  Shared Memory / SM       : " << p.sharedMemPerMultiprocessor / 1024.0 << " KiB\n"
              << "  Registers / Block        : " << p.regsPerBlock << '\n'
              << "  Registers / SM           : " << p.regsPerMultiprocessor << '\n'
              << "  Max Threads / Block      : " << p.maxThreadsPerBlock << '\n'
              << "  Max Threads / SM         : " << p.maxThreadsPerMultiProcessor << '\n'
              << "  Warp Size                : " << p.warpSize << '\n'
              << "  Max Block Dimensions     : " << p.maxThreadsDim[0] << 'x' << p.maxThreadsDim[1] << 'x' << p.maxThreadsDim[2] << '\n'
              << "  Max Grid Dimensions      : " << p.maxGridSize[0] << 'x' << p.maxGridSize[1] << 'x' << p.maxGridSize[2] << '\n'
              << "  Memory Clock             : " << p.memoryClockRate / 1000.0 << " MHz\n"
              << "  Memory Bus Width         : " << p.memoryBusWidth << " bit\n"
              << "  Theoretical Bandwidth    : " << mem_bw << " GB/s\n"
              << "  Concurrent Kernels       : " << (p.concurrentKernels ? "yes" : "no") << '\n'
              << "  Managed Memory           : " << (p.managedMemory ? "yes" : "no") << '\n'
              << "  Concurrent Managed Access: " << (p.concurrentManagedAccess ? "yes" : "no") << "\n\n";
  }
}

} // namespace cudax
