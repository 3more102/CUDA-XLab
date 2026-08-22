#pragma once

#include <chrono>

namespace cudax {

class CpuTimer {
 public:
  using clock = std::chrono::steady_clock;

  void start() { start_ = clock::now(); }
  double stop_ms() const {
    const auto end = clock::now();
    return std::chrono::duration<double, std::milli>(end - start_).count();
  }

 private:
  clock::time_point start_{clock::now()};
};

} // namespace cudax
