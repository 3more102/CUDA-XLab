#pragma once

#include "cudax/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cudax {

template <typename T>
ValidationResult validate_vectors(const std::vector<T>& expected,
                                  const std::vector<T>& actual,
                                  double atol = 1e-5,
                                  double rtol = 1e-5) {
  if (expected.size() != actual.size()) {
    throw std::invalid_argument("validate_vectors: size mismatch");
  }

  ValidationResult out{true, 0.0, 0.0};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const double e = static_cast<double>(expected[i]);
    const double a = static_cast<double>(actual[i]);
    // Invalid numbers cannot certify agreement. Report maximum errors only
    // over finite pairs so failed results keep usable CSV/JSON diagnostics.
    if (!std::isfinite(e) || !std::isfinite(a)) {
      out.passed = false;
      continue;
    }
    const double abs_err = std::abs(e - a);
    const double rel_err = abs_err / std::max(std::abs(e), std::numeric_limits<double>::epsilon());
    out.max_abs_error = std::max(out.max_abs_error, abs_err);
    out.max_rel_error = std::max(out.max_rel_error, rel_err);
    if (abs_err > atol + rtol * std::abs(e)) {
      out.passed = false;
    }
  }
  return out;
}

} // namespace cudax
