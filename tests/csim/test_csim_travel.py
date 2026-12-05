"""Full-speed travel in csim matches entity.path._full_speed_travel."""

import ctypes
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from entity.path import _full_speed_travel

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "csim" / "build" / "libcsim.so"


def _load():
    subprocess.run(
        ["make", "-C", str(ROOT / "csim")],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(LIBRARY))
    library.csim_full_speed_travel.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    library.csim_full_speed_travel.restype = None
    return library


def _updated_speed(speed, max_speed, acceleration, deceleration, dt_ms):
    """The speed ``_full_speed_travel`` uses, which that function does not return."""

    if speed < max_speed:
        accelerated = speed + acceleration * dt_ms
        return accelerated if accelerated < max_speed else max_speed
    if speed > max_speed:
        decelerated = speed - deceleration * dt_ms
        return decelerated if decelerated > max_speed else max_speed
    return speed


def _python_travel(speed, max_speed, acceleration, deceleration, dt_ms):
    metro = SimpleNamespace(
        speed=speed,
        max_speed=max_speed,
        acceleration_per_ms=acceleration,
        deceleration_per_ms=deceleration,
    )
    return _full_speed_travel(metro, dt_ms)


class TestFullSpeedTravel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.lib = _load()
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or error.stdout or "").strip()
            raise AssertionError(
                f"make -C csim failed ({error.returncode}): {detail}. "
                "A C compiler is required to check csim against the Python travel."
            ) from error

    def travel(self, speed, max_speed, acceleration, deceleration, dt_ms):
        new_speed = ctypes.c_double()
        travelled = ctypes.c_double()
        self.lib.csim_full_speed_travel(
            speed,
            max_speed,
            acceleration,
            deceleration,
            dt_ms,
            ctypes.byref(new_speed),
            ctypes.byref(travelled),
        )
        return new_speed.value, travelled.value

    def assert_matches(self, speed, max_speed, acceleration, deceleration, dt_ms):
        new_speed, travelled = self.travel(
            speed, max_speed, acceleration, deceleration, dt_ms
        )
        python_travel = _python_travel(
            speed, max_speed, acceleration, deceleration, dt_ms
        )
        self.assertEqual(
            travelled,
            python_travel,
            f"travel from speed {speed} toward {max_speed} over {dt_ms} ms",
        )
        self.assertEqual(
            new_speed,
            _updated_speed(speed, max_speed, acceleration, deceleration, dt_ms),
        )

    def test_holds_top_speed(self):
        self.assert_matches(0.130, 0.130, 55 / 1_000_000, 110 / 1_000_000, 16)

    def test_accelerates_without_reaching_top_speed(self):
        self.assert_matches(0.0, 0.130, 55 / 1_000_000, 110 / 1_000_000, 16)

    def test_clamps_at_top_speed(self):
        self.assert_matches(0.129, 0.130, 55 / 1_000_000, 110 / 1_000_000, 1000)

    def test_decelerates_toward_top_speed(self):
        self.assert_matches(0.2, 0.130, 55 / 1_000_000, 110 / 1_000_000, 16)

    def test_clamps_down_to_top_speed(self):
        self.assert_matches(0.131, 0.130, 55 / 1_000_000, 110 / 1_000_000, 1000)

    def test_zero_dt_does_not_move(self):
        self.assert_matches(0.05, 0.130, 55 / 1_000_000, 110 / 1_000_000, 0)


if __name__ == "__main__":
    unittest.main()
