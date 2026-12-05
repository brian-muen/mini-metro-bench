"""csim_native_reseed_schedule redraws the unopened stations and nothing else.

A lookahead fork reseeded with csim_reseed alone still carries the reset-time
station schedule, so it knows where and when every future station opens. The
schedule redraw must change those stations while leaving the opened map intact.
"""

import ctypes
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "csim")]

from csim_env import CsimEnv  # noqa: E402


def plan(lib, world):
    rows = []
    x, y, shape, step = ctypes.c_double(), ctypes.c_double(), ctypes.c_int(), ctypes.c_int()
    for i in range(lib.csim_native_station_total(world)):
        lib.csim_native_station_plan(
            world, i, ctypes.byref(x), ctypes.byref(y), ctypes.byref(shape), ctypes.byref(step)
        )
        rows.append((x.value, y.value, shape.value, step.value))
    return rows


class ReseedScheduleTest(unittest.TestCase):
    def setUp(self):
        self.env = CsimEnv("mini-metro-env")
        self.env.reset(8)
        lib = self.env.lib
        lib.csim_native_station_total.argtypes = [ctypes.c_void_p]
        lib.csim_native_station_plan.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4
        step = 0
        for _ in range(30):  # ten minutes of game time, so some stations have opened
            _carry, step, _status = self.env.coast(20_000, step)

    def tearDown(self):
        self.env.close()

    def test_redraw_keeps_opened_and_changes_future(self):
        lib, world = self.env.lib, self.env.world
        opened = lib.csim_station_count(world)
        now_steps = lib.csim_time_ms(world) * 60 // 1000
        a, b, plain = self.env.fork(), self.env.fork(), self.env.fork()
        try:
            lib.csim_reseed(plain.world, 1)
            lib.csim_native_reseed_schedule(a.world, 1)
            lib.csim_native_reseed_schedule(b.world, 2)
            truth, pa, pb = plan(lib, world), plan(lib, a.world), plan(lib, b.world)
            self.assertGreater(opened, 3)
            self.assertEqual(plan(lib, plain.world), truth)  # the leak this fixes
            self.assertEqual(pa[:opened], truth[:opened])
            self.assertEqual(pb[:opened], truth[:opened])
            future = len(truth) - opened
            self.assertGreater(sum(p != q for p, q in zip(pa[opened:], truth[opened:])), future // 2)
            self.assertGreater(sum(p != q for p, q in zip(pa[opened:], pb[opened:])), future // 2)
            steps = [row[3] for row in pa[opened:]]
            self.assertEqual(steps, sorted(steps))
            self.assertGreater(min(steps), now_steps)
            for fork in (a, b):  # the redrawn world still runs (no lines: it may end)
                before = lib.csim_time_ms(fork.world)
                step = 0
                for _ in range(5):
                    _carry, step, _status = fork.coast(5_000, step)
                self.assertTrue(
                    lib.csim_time_ms(fork.world) > before or lib.csim_game_over(fork.world)
                )
        finally:
            for fork in (a, b, plain):
                fork.close()


if __name__ == "__main__":
    unittest.main()
