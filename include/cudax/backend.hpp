#pragma once

#include "cudax/types.hpp"

#include <string>

namespace cudax {

bool cuda_available();
std::string cuda_unavailable_reason();
void print_device_info();
BenchmarkResult run_vector_add(const VectorAddOptions& options);
BenchmarkResult run_matrix_add(int rows, int cols, int block_x, int block_y, int iterations);
BenchmarkResult run_matmul(const MatmulOptions& options, const std::string& implementation);
BenchmarkResult run_reduction(const ReductionOptions& options, const std::string& implementation);
BenchmarkResult run_scan(const ScanOptions& options, const std::string& implementation);
BenchmarkResult run_histogram(const HistogramOptions& options, const std::string& implementation);
BenchmarkResult run_convolution(const ConvolutionOptions& options, const std::string& implementation);
void run_memory_benchmark(std::size_t bytes, int iterations);
void run_advanced_demo(const std::string& name, std::size_t size, int iterations);
BenchmarkResult run_image_pipeline(const std::string& input_path, const std::string& output_path, int threshold, float brightness, float contrast, bool sharpen);
BenchmarkResult run_monte_carlo(std::uint64_t samples, int block_size, int iterations);
BenchmarkResult run_nbody(std::size_t particles, int steps, int block_size, const std::string& implementation);
BenchmarkResult run_neural(std::size_t batch, int input_dim, int hidden_dim, int output_dim);
void run_fft(std::size_t length, int batches, int iterations);
void run_fft2d(int width, int height, int iterations);

} // namespace cudax
