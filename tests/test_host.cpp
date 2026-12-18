#include "cudax/benchmark.hpp"
#include "cudax/cpu_algorithms.hpp"
#include "cudax/validation.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <locale>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
int failures = 0;
struct DecimalComma : std::numpunct<char> {
  char do_decimal_point() const override { return ','; }
};

struct ExportFixture {
  std::filesystem::path path;
  std::locale previous = std::locale();

  ~ExportFixture() {
    std::locale::global(previous);
    std::error_code cleanup_error;
    std::filesystem::remove_all(path, cleanup_error);
  }
};

std::string read_text(const std::filesystem::path& path) {
  std::ifstream input(path);
  return {std::istreambuf_iterator<char>(input), {}};
}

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
    auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ("cudax-export-test-" + std::to_string(id));
    if (!std::filesystem::create_directory(path)) return 1;
    ExportFixture fixture{path};
    std::locale::global(std::locale(std::locale::classic(), new DecimalComma));
    cudax::BenchmarkResult result;
    result.algorithm = "synthetic";
    result.implementation = "fixture";
    result.kernel_ms = 1.25;
    result.validation.max_abs_error = 0.125;
    cudax::write_csv({result}, (path / "result.csv").string());
    cudax::write_json({result}, (path / "result.json").string());
    const auto exported_csv = read_text(path / "result.csv");
    const auto exported_json = read_text(path / "result.json");
    check(exported_csv.find(",0,1.25,0,") != std::string::npos,
          "CSV uses decimal points even with a decimal-comma locale");
    check(exported_json.find("\"kernel_ms\": 1.25,") != std::string::npos &&
          exported_json.find("\"max_abs_error\": 0.125,") != std::string::npos,
          "JSON numbers use decimal points even with a decimal-comma locale");
  }
  if (failures == 0) std::cout << "All host tests passed\n";
  return failures == 0 ? 0 : 1;
}
