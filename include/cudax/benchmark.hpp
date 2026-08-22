#pragma once

#include "cudax/types.hpp"

#include <iosfwd>
#include <string>
#include <vector>

namespace cudax {

void print_result(const BenchmarkResult& result, std::ostream& os);
void write_csv(const std::vector<BenchmarkResult>& results, const std::string& path);
void write_json(const std::vector<BenchmarkResult>& results, const std::string& path);

} // namespace cudax
