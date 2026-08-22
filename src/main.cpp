#include "cudax/backend.hpp"
#include "cudax/benchmark.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

void usage() {
  std::cout << R"(CUDA-XLab - High-Performance GPU Computing and Parallel Algorithms Platform

Usage:
  cuda_xlab device-info
  cuda_xlab vector-add [--size N] [--block-size N] [--iterations N] [--streams N]
  cuda_xlab matrix-add [--rows N] [--cols N] [--block-x N] [--block-y N] [--iterations N]
  cuda_xlab matmul [--m N] [--n N] [--k N] [--tile N] [--impl naive|tiled|cublas]
  cuda_xlab reduction [--size N] [--block-size N] [--impl interleaved|sequential|shared|first-add|warp|shuffle]
  cuda_xlab scan [--size N] [--inclusive] [--impl naive|cub]
  cuda_xlab histogram [--size N] [--bins N] [--impl global|shared]
  cuda_xlab convolution [--width N] [--height N] [--radius N] [--impl naive|constant|tiled|optimized]
  cuda_xlab memory [--bytes N] [--iterations N]
  cuda_xlab image --input image.ppm --output-image out.pgm [--threshold N] [--brightness X] [--contrast X] [--sharpen]
  cuda_xlab monte-carlo [--samples N] [--block-size N] [--iterations N]
  cuda_xlab nbody [--particles N] [--steps N] [--block-size N] [--impl global|tiled]
  cuda_xlab neural [--batch N] [--input-dim N] [--hidden-dim N] [--output-dim N]
  cuda_xlab fft [--size N] [--batches N] [--iterations N]
  cuda_xlab fft2d [--width N] [--height N] [--iterations N]
  cuda_xlab advanced --name streams|unified-memory|warp|atomics|graphs|coalescing|bank-conflicts|divergence|cooperative|thrust|tensor-cores|multi-gpu|occupancy|driver-api [--size N]
  cuda_xlab help

Common output flags:
  --output PATH.csv|PATH.json

Notes:
  * CUDA kernels are built only when nvcc/CUDAToolkit are detected.
  * No benchmark number is generated or reported unless the corresponding code ran.
)";
}

std::string value_after(int argc, char** argv, std::string_view key, std::string fallback = {}) {
  for (int i = 2; i + 1 < argc; ++i) {
    if (argv[i] == key) return argv[i + 1];
  }
  return fallback;
}

bool has_flag(int argc, char** argv, std::string_view key) {
  for (int i = 2; i < argc; ++i) if (argv[i] == key) return true;
  return false;
}

std::size_t size_arg(int argc, char** argv, std::string_view key, std::size_t fallback) {
  auto s = value_after(argc, argv, key);
  return s.empty() ? fallback : static_cast<std::size_t>(std::stoull(s));
}

int int_arg(int argc, char** argv, std::string_view key, int fallback) {
  auto s = value_after(argc, argv, key);
  return s.empty() ? fallback : std::stoi(s);
}

float float_arg(int argc, char** argv, std::string_view key, float fallback) {
  auto s = value_after(argc, argv, key);
  return s.empty() ? fallback : std::stof(s);
}

void maybe_write(const cudax::BenchmarkResult& r, int argc, char** argv) {
  const auto path = value_after(argc, argv, "--output");
  if (path.empty()) return;
  const std::vector<cudax::BenchmarkResult> results{r};
  if (path.size() >= 5 && path.ends_with(".json")) cudax::write_json(results, path);
  else cudax::write_csv(results, path);
  std::cout << "[CUDA-XLab] Wrote benchmark result: " << path << '\n';
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || std::string_view(argv[1]) == "help" || std::string_view(argv[1]) == "--help") {
      usage();
      return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "device-info") {
      cudax::print_device_info();
      return cudax::cuda_available() ? 0 : 2;
    }

    if (!cudax::cuda_available()) {
      std::cerr << "[CUDA-XLab] CUDA backend unavailable: " << cudax::cuda_unavailable_reason() << '\n';
      return 2;
    }

    cudax::BenchmarkResult result;
    if (cmd == "vector-add") {
      cudax::VectorAddOptions o;
      o.size = size_arg(argc, argv, "--size", o.size);
      o.block_size = int_arg(argc, argv, "--block-size", o.block_size);
      o.iterations = int_arg(argc, argv, "--iterations", o.iterations);
      o.streams = int_arg(argc, argv, "--streams", o.streams);
      o.verify = !has_flag(argc, argv, "--no-verify");
      result = cudax::run_vector_add(o);
    } else if (cmd == "matrix-add") {
      result = cudax::run_matrix_add(int_arg(argc, argv, "--rows", 4096),
                                     int_arg(argc, argv, "--cols", 4096),
                                     int_arg(argc, argv, "--block-x", 16),
                                     int_arg(argc, argv, "--block-y", 16),
                                     int_arg(argc, argv, "--iterations", 10));
    } else if (cmd == "matmul") {
      cudax::MatmulOptions o;
      o.m = int_arg(argc, argv, "--m", o.m);
      o.n = int_arg(argc, argv, "--n", o.n);
      o.k = int_arg(argc, argv, "--k", o.k);
      o.tile = int_arg(argc, argv, "--tile", o.tile);
      o.iterations = int_arg(argc, argv, "--iterations", o.iterations);
      result = cudax::run_matmul(o, value_after(argc, argv, "--impl", "tiled"));
    } else if (cmd == "reduction") {
      cudax::ReductionOptions o;
      o.size = size_arg(argc, argv, "--size", o.size);
      o.block_size = int_arg(argc, argv, "--block-size", o.block_size);
      o.iterations = int_arg(argc, argv, "--iterations", o.iterations);
      result = cudax::run_reduction(o, value_after(argc, argv, "--impl", "shuffle"));
    } else if (cmd == "scan") {
      cudax::ScanOptions o;
      o.size = size_arg(argc, argv, "--size", o.size);
      o.block_size = int_arg(argc, argv, "--block-size", o.block_size);
      o.inclusive = has_flag(argc, argv, "--inclusive");
      result = cudax::run_scan(o, value_after(argc, argv, "--impl", "cub"));
    } else if (cmd == "histogram") {
      cudax::HistogramOptions o;
      o.size = size_arg(argc, argv, "--size", o.size);
      o.bins = int_arg(argc, argv, "--bins", o.bins);
      o.block_size = int_arg(argc, argv, "--block-size", o.block_size);
      result = cudax::run_histogram(o, value_after(argc, argv, "--impl", "shared"));
    } else if (cmd == "convolution") {
      cudax::ConvolutionOptions o;
      o.width = int_arg(argc, argv, "--width", o.width);
      o.height = int_arg(argc, argv, "--height", o.height);
      o.radius = int_arg(argc, argv, "--radius", o.radius);
      o.block_x = int_arg(argc, argv, "--block-x", o.block_x);
      o.block_y = int_arg(argc, argv, "--block-y", o.block_y);
      result = cudax::run_convolution(o, value_after(argc, argv, "--impl", "constant"));
    } else if (cmd == "image") {
      const auto input = value_after(argc, argv, "--input");
      const auto output = value_after(argc, argv, "--output-image", "benchmarks/results/image_output.pgm");
      if (input.empty()) throw std::invalid_argument("image requires --input PATH.pgm");
      result = cudax::run_image_pipeline(input, output, int_arg(argc, argv, "--threshold", 80), float_arg(argc, argv, "--brightness", 0.0f), float_arg(argc, argv, "--contrast", 1.0f), has_flag(argc, argv, "--sharpen"));
    } else if (cmd == "monte-carlo") {
      result = cudax::run_monte_carlo(size_arg(argc, argv, "--samples", 10000000),
                                      int_arg(argc, argv, "--block-size", 256),
                                      int_arg(argc, argv, "--iterations", 5));
    } else if (cmd == "nbody") {
      result = cudax::run_nbody(size_arg(argc, argv, "--particles", 4096),
                                int_arg(argc, argv, "--steps", 1),
                                int_arg(argc, argv, "--block-size", 256),
                                value_after(argc, argv, "--impl", "tiled"));
    } else if (cmd == "neural") {
      result = cudax::run_neural(size_arg(argc, argv, "--batch", 256),
                                 int_arg(argc, argv, "--input-dim", 128),
                                 int_arg(argc, argv, "--hidden-dim", 256),
                                 int_arg(argc, argv, "--output-dim", 16));
    } else if (cmd == "fft") {
      cudax::run_fft(size_arg(argc, argv, "--size", 1u << 20),
                     int_arg(argc, argv, "--batches", 1),
                     int_arg(argc, argv, "--iterations", 10));
      return 0;
    } else if (cmd == "fft2d") {
      cudax::run_fft2d(int_arg(argc, argv, "--width", 2048),
                       int_arg(argc, argv, "--height", 2048),
                       int_arg(argc, argv, "--iterations", 10));
      return 0;
    } else if (cmd == "memory") {
      cudax::run_memory_benchmark(size_arg(argc, argv, "--bytes", 256ull << 20),
                                  int_arg(argc, argv, "--iterations", 20));
      return 0;
    } else if (cmd == "advanced") {
      const auto name = value_after(argc, argv, "--name");
      if (name.empty()) throw std::invalid_argument("advanced requires --name");
      cudax::run_advanced_demo(name, size_arg(argc, argv, "--size", 1ull << 24),
                               int_arg(argc, argv, "--iterations", 20));
      return 0;
    } else {
      throw std::invalid_argument("Unknown command: " + cmd);
    }

    cudax::print_result(result, std::cout);
    maybe_write(result, argc, argv);
    return result.validation.passed ? 0 : 3;
  } catch (const std::exception& e) {
    std::cerr << "[CUDA-XLab] ERROR: " << e.what() << '\n';
    return 1;
  }
}
