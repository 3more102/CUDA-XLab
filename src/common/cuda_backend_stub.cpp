#include "cudax/backend.hpp"

#include <iostream>
#include <stdexcept>

namespace cudax {
namespace {
[[noreturn]] void unavailable() {
  throw std::runtime_error("CUDA backend is not built. Install the NVIDIA CUDA Toolkit and configure with -DCUDAX_ENABLE_CUDA=ON.");
}
}

bool cuda_available() { return false; }
std::string cuda_unavailable_reason() { return "CUDA compiler/toolkit was not detected at configure time."; }
void print_device_info() {
  std::cout << "[CUDA-XLab] CUDA backend unavailable: " << cuda_unavailable_reason() << '\n';
}
BenchmarkResult run_vector_add(const VectorAddOptions&) { unavailable(); }
BenchmarkResult run_matrix_add(int, int, int, int, int) { unavailable(); }
BenchmarkResult run_matmul(const MatmulOptions&, const std::string&) { unavailable(); }
BenchmarkResult run_reduction(const ReductionOptions&, const std::string&) { unavailable(); }
BenchmarkResult run_scan(const ScanOptions&, const std::string&) { unavailable(); }
BenchmarkResult run_histogram(const HistogramOptions&, const std::string&) { unavailable(); }
BenchmarkResult run_convolution(const ConvolutionOptions&, const std::string&) { unavailable(); }
void run_memory_benchmark(std::size_t, int) { unavailable(); }
void run_advanced_demo(const std::string&, std::size_t, int) { unavailable(); }
BenchmarkResult run_image_pipeline(const std::string&, const std::string&, int, float, float, bool) { unavailable(); }
BenchmarkResult run_monte_carlo(std::uint64_t, int, int) { unavailable(); }
BenchmarkResult run_nbody(std::size_t, int, int, const std::string&) { unavailable(); }
BenchmarkResult run_neural(std::size_t, int, int, int) { unavailable(); }
void run_fft(std::size_t, int, int) { unavailable(); }
void run_fft2d(int, int, int) { unavailable(); }

} // namespace cudax
