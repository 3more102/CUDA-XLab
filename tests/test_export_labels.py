import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("c++"), "host C++ compiler unavailable")
class ExportLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sandbox = tempfile.TemporaryDirectory()
        cls.addClassCleanup(sandbox.cleanup)
        cls.folder = Path(sandbox.name)
        driver = cls.folder / "driver.cpp"
        driver.write_text(r"""
#include "cudax/benchmark.hpp"
int main() {
  cudax::BenchmarkResult result{};
  result.algorithm = "reduction,sum";
  result.implementation = "fast \"variant\"";
  result.gpu_name = "Mock \"GPU\", v2\r\nrevA";
  result.cuda_version = "sample\tCUDA";
  cudax::write_csv({result}, "result.csv");
  cudax::write_json({result}, "result.json");
}
""")
        exe = cls.folder / "driver"
        subprocess.run(["c++", "-std=c++17", "-I", str(ROOT / "include"), str(driver),
                        str(ROOT / "src/common/benchmark.cpp"), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], cwd=cls.folder, check=True)

    def check_labels(self, row):
        self.assertEqual(row["algorithm"], "reduction,sum")
        self.assertEqual(row["implementation"], 'fast "variant"')
        self.assertEqual(row["gpu_name"], 'Mock "GPU", v2\r\nrevA')
        self.assertEqual(row["cuda_version"], "sample\tCUDA")

    def test_csv_labels_remain_a_single_record(self):
        with (self.folder / "result.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream, strict=True))
        self.assertEqual(len(rows), 1)
        self.assertNotIn(None, rows[0])
        self.check_labels(rows[0])

    def test_json_labels_round_trip(self):
        rows = json.loads((self.folder / "result.json").read_text())
        self.assertEqual(len(rows), 1)
        self.check_labels(rows[0])
