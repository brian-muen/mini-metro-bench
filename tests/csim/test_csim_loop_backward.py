"""A backward train on a C loop line goes round past the seam instead of sticking there."""

import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestCsimLoopBackward(unittest.TestCase):
    def test_backward_train_visits_every_segment_of_a_loop(self):
        subprocess.run(
            ["make", "-C", str(ROOT / "csim")], check=True, capture_output=True
        )
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "loop_backward"
            result = subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(ROOT / "csim/include"),
                    "-I",
                    str(ROOT / "csim/src"),
                    str(ROOT / "tests/csim/csim_loop_backward.c"),
                    str(ROOT / "csim/build/libcsim.so"),
                    "-lm",
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(
                [str(binary)],
                cwd=ROOT / "csim",
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
