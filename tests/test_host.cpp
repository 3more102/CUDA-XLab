#include "cudax/cpu_algorithms.hpp"
#include "cudax/validation.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {
int failures = 0;
void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++failures;
  }
}
}

int main() {
  {
    std::vector<float> a{1,2,3,4}, b{5,6,7,8}, c(4);
    cudax::cpu::vector_add(a.data(), b.data(), c.data(), c.size());
    check((c == std::vector<float>{6,8,10,12}), "vector_add");
  }
  {
    const float a[] = {1,2,3,4};
    const float b[] = {5,6,7,8};
    float c[4]{};
    cudax::cpu::matmul(a,b,c,2,2,2);
    check(std::abs(c[0]-19) < 1e-6 && std::abs(c[1]-22) < 1e-6 &&
          std::abs(c[2]-43) < 1e-6 && std::abs(c[3]-50) < 1e-6, "matmul");
  }
  {
    std::vector<float> x{1,2,3,4};
    check(std::abs(cudax::cpu::reduce_sum(x.data(), x.size()) - 10.0) < 1e-9, "reduce_sum");
    std::vector<float> ex(4), in(4);
    cudax::cpu::exclusive_scan(x.data(), ex.data(), x.size());
    cudax::cpu::inclusive_scan(x.data(), in.data(), x.size());
    check((ex == std::vector<float>{0,1,3,6}), "exclusive_scan");
    check((in == std::vector<float>{1,3,6,10}), "inclusive_scan");
  }
  {
    std::vector<std::uint8_t> data{0,1,1,2,2,2};
    std::uint32_t bins[4]{};
    cudax::cpu::histogram_u8(data.data(), data.size(), bins, 4);
    check(bins[0]==1 && bins[1]==2 && bins[2]==3 && bins[3]==0, "histogram");
  }
  {
    std::vector<float> e{1,2,3}, a{1,2.000001f,3};
    auto v = cudax::validate_vectors(e,a,1e-4,1e-4);
    check(v.passed, "validation tolerance");
  }
  {
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    using Vec = std::vector<double>;
    check(!cudax::validate_vectors(Vec{1}, Vec{nan}).passed,
          "NaN output fails validation");
    check(!cudax::validate_vectors(Vec{nan}, Vec{1}).passed,
          "NaN reference fails validation");
    check(!cudax::validate_vectors(Vec{inf}, Vec{inf}).passed,
          "matching infinities fail validation");
    const auto mixed = cudax::validate_vectors(Vec{2, 1}, Vec{2.5, inf});
    check(!mixed.passed && mixed.max_abs_error == 0.5 && mixed.max_rel_error == 0.25,
          "non-finite pairs fail while finite pair diagnostics remain reportable");
  }
  if (failures == 0) std::cout << "All host tests passed\n";
  return failures == 0 ? 0 : 1;
}
