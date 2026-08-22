#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cudax::cpu {

void vector_add(const float* a, const float* b, float* c, std::size_t n);
void matrix_add(const float* a, const float* b, float* c, int rows, int cols);
void matmul(const float* a, const float* b, float* c, int m, int n, int k);
double reduce_sum(const float* data, std::size_t n);
void exclusive_scan(const float* in, float* out, std::size_t n);
void inclusive_scan(const float* in, float* out, std::size_t n);
void histogram_u8(const std::uint8_t* data, std::size_t n, std::uint32_t* bins, int num_bins);
void convolution2d(const float* in, float* out, int width, int height,
                   const float* filter, int radius);

} // namespace cudax::cpu
