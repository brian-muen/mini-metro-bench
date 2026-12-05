"""Compile and run native rule contracts without importing the Python game."""

import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestNativeRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-C", str(ROOT / "csim")], check=True, capture_output=True
        )
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.binary = Path(cls.directory.name) / "native-rules"
        subprocess.run(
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
                str(ROOT / "tests/csim/csim_native_rules.c"),
                str(ROOT / "csim/build/libcsim.so"),
                "-lm",
                "-o",
                str(cls.binary),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def check_contract(self, name):
        result = subprocess.run(
            [str(self.binary), name],
            cwd=ROOT / "csim",
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stopped_train_freezes_its_world_station_timer(self):
        self.check_contract("timer")

    def test_routed_bends_arc_lengths_persistent_corners_and_sharp_stops(self):
        self.check_contract("geometry")

    def test_water_boundaries_tunnel_budget_atomic_rejection_and_refund(self):
        self.check_contract("water")

    def test_cloned_and_interleaved_worlds_have_independent_passenger_ids(self):
        self.check_contract("worlds")

    def test_empty_train_stops_and_restarts_at_a_terminal(self):
        self.check_contract("arrival")

    def test_headway_uses_directional_track_distance_and_stable_train_order(self):
        self.check_contract("headway")

    def test_pass_through_arrival_freezes_timer_for_the_arrival_tick(self):
        self.check_contract("passing")

    def test_explicit_loop_closure_preserves_the_distinct_station_limit(self):
        self.check_contract("capacity")
