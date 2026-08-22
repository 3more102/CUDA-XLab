#include "cudax/cpu_algorithms.hpp"

#include <algorithm>
#include <numeric>

namespace cudax::cpu {

void vector_add(const float* a, const float* b, float* c, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

void matrix_add(const float* a, const float* b, float* c, int rows, int cols) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  vector_add(a, b, c, n);
}

void matmul(const float* a, const float* b, float* c, int m, int n, int k) {
  std::fill(c, c + static_cast<std::size_t>(m) * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int p = 0; p < k; ++p) {
      const float av = a[static_cast<std::size_t>(i) * k + p];
      for (int j = 0; j < n; ++j) {
        c[static_cast<std::size_t>(i) * n + j] += av * b[static_cast<std::size_t>(p) * n + j];
      }
    }
  }
}

double reduce_sum(const float* data, std::size_t n) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) sum += static_cast<double>(data[i]);
  return sum;
}

void exclusive_scan(const float* in, float* out, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = acc;
    acc += in[i];
  }
}

void inclusive_scan(const float* in, float* out, std::size_t n) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    acc += in[i];
    out[i] = acc;
  }
}

void histogram_u8(const std::uint8_t* data, std::size_t n, std::uint32_t* bins, int num_bins) {
  std::fill(bins, bins + num_bins, 0u);
  for (std::size_t i = 0; i < n; ++i) {
    const int v = static_cast<int>(data[i]);
    if (v < num_bins) ++bins[v];
  }
}

void convolution2d(const float* in, float* out, int width, int height,
                   const float* filter, int radius) {
  const int fw = 2 * radius + 1;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int fy = -radius; fy <= radius; ++fy) {
        const int iy = std::clamp(y + fy, 0, height - 1);
        for (int fx = -radius; fx <= radius; ++fx) {
          const int ix = std::clamp(x + fx, 0, width - 1);
          const float coeff = filter[static_cast<std::size_t>(fy + radius) * fw + (fx + radius)];
          sum += in[static_cast<std::size_t>(iy) * width + ix] * coeff;
        }
      }
      out[static_cast<std::size_t>(y) * width + x] = sum;
    }
  }
}

} // namespace cudax::cpu
