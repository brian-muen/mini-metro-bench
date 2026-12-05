"""Native time routing chooses trains using time, occupancy and live poses."""

import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestNativeRouting(unittest.TestCase):
    def test_specific_trains_capacity_continuation_and_faster_routes(self):
        subprocess.run(
            ["make", "-C", str(ROOT / "csim")], check=True, capture_output=True
        )
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "routing"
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
                    str(ROOT / "tests/csim/csim_native_routing.c"),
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
