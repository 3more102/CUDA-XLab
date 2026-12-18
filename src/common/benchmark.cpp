#include "cudax/benchmark.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace cudax {
namespace {
std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      default: {
        const auto byte = static_cast<unsigned char>(c);
        if (byte < 0x20) {
          static constexpr char hex[] = "0123456789abcdef";
          out += "\\u00";
          out += hex[byte >> 4];
          out += hex[byte & 0xf];
        } else {
          out += c;
        }
      }
    }
  }
  return out;
}
std::string csv_field(const std::string& s, bool always_quote = false) {
  if (!always_quote && s.find_first_of(",\"\r\n") == std::string::npos) return s;
  std::string field = "\"";
  for (char c : s) {
    if (c == '"') field += '"';
    field += c;
  }
  field += '"';
  return field;
}
void ensure_parent(const std::string& path) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
}
}

void print_result(const BenchmarkResult& r, std::ostream& os) {
  os << "[CUDA-XLab] Workload: " << r.algorithm << '\n'
     << "[CUDA-XLab] Implementation: " << r.implementation << '\n';
  if (!r.gpu_name.empty()) os << "[CUDA-XLab] GPU: " << r.gpu_name << '\n';
  if (!r.cuda_version.empty()) os << "[CUDA-XLab] CUDA: " << r.cuda_version << '\n';
  os << std::fixed << std::setprecision(4)
     << "CPU Time       : " << r.cpu_ms << " ms\n"
     << "H2D Time       : " << r.h2d_ms << " ms\n"
     << "CUDA Kernel    : " << r.kernel_ms << " ms\n"
     << "D2H Time       : " << r.d2h_ms << " ms\n"
     << "GPU Total      : " << r.gpu_total_ms << " ms\n"
     << "Speedup        : " << r.speedup << "x\n";
  if (r.gflops > 0.0) os << "Performance    : " << r.gflops << " GFLOP/s\n";
  if (r.effective_bandwidth_gbps > 0.0) os << "Bandwidth      : " << r.effective_bandwidth_gbps << " GB/s\n";
  os << "Validation     : " << (r.validation.passed ? "PASS" : "FAIL") << '\n'
     << "Max Abs Error  : " << r.validation.max_abs_error << '\n'
     << "Max Rel Error  : " << r.validation.max_rel_error << '\n';
}

void write_csv(const std::vector<BenchmarkResult>& results, const std::string& path) {
  ensure_parent(path);
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot open CSV output: " + path);
  f << "algorithm,implementation,problem_size,block_size,grid_size,h2d_ms,kernel_ms,d2h_ms,gpu_total_ms,cpu_ms,speedup,throughput,gflops,effective_bandwidth_gbps,validation,max_abs_error,max_rel_error,gpu_name,cuda_version\n";
  f << std::setprecision(10);
  for (const auto& r : results) {
    f << csv_field(r.algorithm) << ',' << csv_field(r.implementation) << ',' << r.problem_size << ',' << r.block_size << ','
      << r.grid_size << ',' << r.h2d_ms << ',' << r.kernel_ms << ',' << r.d2h_ms << ',' << r.gpu_total_ms << ','
      << r.cpu_ms << ',' << r.speedup << ',' << r.throughput << ',' << r.gflops << ',' << r.effective_bandwidth_gbps << ','
      << (r.validation.passed ? "PASS" : "FAIL") << ',' << r.validation.max_abs_error << ',' << r.validation.max_rel_error << ','
      << csv_field(r.gpu_name, true) << ',' << csv_field(r.cuda_version, true) << '\n';
  }
}

void write_json(const std::vector<BenchmarkResult>& results, const std::string& path) {
  ensure_parent(path);
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot open JSON output: " + path);
  f << "[\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    f << "  {\n"
      << "    \"algorithm\": \"" << json_escape(r.algorithm) << "\",\n"
      << "    \"implementation\": \"" << json_escape(r.implementation) << "\",\n"
      << "    \"problem_size\": " << r.problem_size << ",\n"
      << "    \"block_size\": " << r.block_size << ",\n"
      << "    \"grid_size\": " << r.grid_size << ",\n"
      << "    \"h2d_ms\": " << r.h2d_ms << ",\n"
      << "    \"kernel_ms\": " << r.kernel_ms << ",\n"
      << "    \"d2h_ms\": " << r.d2h_ms << ",\n"
      << "    \"gpu_total_ms\": " << r.gpu_total_ms << ",\n"
      << "    \"cpu_ms\": " << r.cpu_ms << ",\n"
      << "    \"speedup\": " << r.speedup << ",\n"
      << "    \"throughput\": " << r.throughput << ",\n"
      << "    \"gflops\": " << r.gflops << ",\n"
      << "    \"effective_bandwidth_gbps\": " << r.effective_bandwidth_gbps << ",\n"
      << "    \"validation\": {\"passed\": " << (r.validation.passed ? "true" : "false")
      << ", \"max_abs_error\": " << r.validation.max_abs_error
      << ", \"max_rel_error\": " << r.validation.max_rel_error << "},\n"
      << "    \"gpu_name\": \"" << json_escape(r.gpu_name) << "\",\n"
      << "    \"cuda_version\": \"" << json_escape(r.cuda_version) << "\"\n"
      << "  }" << (i + 1 == results.size() ? "\n" : ",\n");
  }
  f << "]\n";
}

} // namespace cudax
