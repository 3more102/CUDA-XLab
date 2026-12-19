import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("make") and shutil.which("bash") and os.name == "posix",
                     "Requires Make and Bash")
class ProfileMakeTests(unittest.TestCase):
    def profile(self, *args):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            (root / "bin").mkdir()
            shutil.copy2(ROOT / "Makefile", root)
            shutil.copy2(ROOT / "scripts" / "profile.sh", root / "scripts")
            for tool in ("cmake", "nsys", "ncu"):
                program = root / "bin" / tool
                program.write_text(
                    '#!/usr/bin/env bash\nprintf "%s:%s\\n" "${0##*/}" "$*"\n',
                    encoding="utf-8",
                )
                program.chmod(0o755)
            env = dict(os.environ, PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
            for variable in ("PROFILE_MODE", "PROFILE_WORKLOAD", "MAKEFLAGS", "MFLAGS"):
                env.pop(variable, None)
            return subprocess.run(["make", "profile", *args], cwd=root, env=env,
                                  text=True, capture_output=True, timeout=15)

    def test_default_dispatches_systems(self):
        result = self.profile()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cmake:-S . -B build", result.stdout)
        self.assertIn("nsys:profile -o profiling/nsight_systems/vector-add "
                      "./build/cuda_xlab vector-add", result.stdout)

    def test_dispatches_compute_and_requested_workload(self):
        result = self.profile("PROFILE_MODE=compute", "PROFILE_WORKLOAD=reduction")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ncu:--set full -o profiling/nsight_compute/reduction "
                      "./build/cuda_xlab reduction", result.stdout)

    def test_invalid_mode_cannot_start_build_or_profiler(self):
        result = self.profile("PROFILE_MODE=bad")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PROFILE_MODE must be systems or compute", result.stderr)
        for invocation in ("cmake:", "nsys:", "ncu:"):
            self.assertNotIn(invocation, result.stdout)
