#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cudax {

struct ValidationResult {
  bool passed{false};
  double max_abs_error{0.0};
  double max_rel_error{0.0};
};

struct BenchmarkResult {
  std::string algorithm;
  std::string implementation;
  std::uint64_t problem_size{0};
  int block_size{0};
  std::uint64_t grid_size{0};
  double h2d_ms{0.0};
  double kernel_ms{0.0};
  double d2h_ms{0.0};
  double gpu_total_ms{0.0};
  double cpu_ms{0.0};
  double speedup{0.0};
  double throughput{0.0};
  double gflops{0.0};
  double effective_bandwidth_gbps{0.0};
  ValidationResult validation{};
  std::string gpu_name;
  std::string cuda_version;
};

struct VectorAddOptions {
  std::size_t size{1u << 20};
  int block_size{256};
  int iterations{10};
  int streams{1};
  bool verify{true};
};

struct MatmulOptions {
  int m{1024};
  int n{1024};
  int k{1024};
  int tile{16};
  int iterations{5};
  bool verify{true};
};

struct ReductionOptions {
  std::size_t size{1u << 24};
  int block_size{256};
  int iterations{10};
  bool verify{true};
};

struct ScanOptions {
  std::size_t size{1u << 20};
  int block_size{256};
  bool inclusive{false};
  bool verify{true};
};

struct HistogramOptions {
  std::size_t size{1u << 24};
  int bins{256};
  int block_size{256};
  bool verify{true};
};

struct ConvolutionOptions {
  int width{2048};
  int height{2048};
  int radius{1};
  int block_x{16};
  int block_y{16};
  bool verify{true};
};

} // namespace cudax
