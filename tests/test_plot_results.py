import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import matplotlib
except ImportError:
    raise unittest.SkipTest("matplotlib is optional for benchmark plots")
matplotlib.use("Agg")
from matplotlib import pyplot as plt

SCRIPT = Path(__file__).resolve().parents[1] / "python" / "plot_results.py"
spec = importlib.util.spec_from_file_location("plot_results", SCRIPT)
plot_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot_results)


class PlotResults(unittest.TestCase):
    def test_one_color_and_legend_entry_per_implementation(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "cases.csv", Path(tmp) / "plot.png"
            source.write_text("problem_size,kernel_ms,implementation\n"
                              "10,0.9,one\n10,0.5,two\n20,1.7,one\n30,0.7,two\n")
            argv = [str(SCRIPT), str(source), "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.object(plt, "subplots", return_value=(fig, ax)):
                plot_results.main()
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(len(ax.collections), 2)
        one, two = ax.collections
        self.assertEqual(one.get_offsets().tolist(), [[10, 0.9], [20, 1.7]])
        self.assertEqual(two.get_offsets().tolist(), [[10, 0.5], [30, 0.7]])
        self.assertNotEqual(one.get_facecolors().tolist(), two.get_facecolors().tolist())
        self.assertEqual([text.get_text() for text in ax.get_legend().get_texts()], ["one", "two"])
