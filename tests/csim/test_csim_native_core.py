"""Standalone native reset inputs and independent per-world random streams."""

import ctypes
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestNativeCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["make", "-C", str(ROOT / "csim")], check=True, capture_output=True
        )
        cls.lib = ctypes.CDLL(str(ROOT / "csim/build/libcsim.so"))
        cls.lib.csim_native_new.argtypes = [
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        cls.lib.csim_native_new.restype = ctypes.c_void_p
        cls.lib.csim_free.argtypes = [ctypes.c_void_p]
        cls.lib.csim_native_station_plan.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]

    def test_native_reset_builds_demand_and_weekly_offers_without_callbacks(self):
        lib = self.lib
        lib.csim_native_pending_count.argtypes = [ctypes.c_void_p]
        lib.csim_native_offer_kind.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.csim_set_week_steps.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.csim_coast.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.csim_week_pending.argtypes = [ctypes.c_void_p]
        lib.csim_act.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        reason = ctypes.create_string_buffer(384)
        world = lib.csim_native_new(300, reason, len(reason))
        self.assertTrue(world, reason.value.decode())
        try:
            self.assertGreater(lib.csim_native_pending_count(world), 0)
            lib.csim_set_week_steps(world, 60)
            budget, step = ctypes.c_int(2000), ctypes.c_int(0)
            self.assertEqual(
                lib.csim_coast(world, ctypes.byref(budget), ctypes.byref(step)), 2
            )
            self.assertTrue(lib.csim_week_pending(world))
            offers = [lib.csim_native_offer_kind(world, i) for i in range(2)]
            self.assertEqual(len(set(offers)), 2)
            self.assertTrue(all(code in (0, 2, 3) for code in offers))
            self.assertEqual(
                lib.csim_act(world, 6, None, 0, 99, 0, reason, len(reason)), 0
            )
            self.assertTrue(lib.csim_week_pending(world))
            self.assertEqual(
                lib.csim_act(world, 6, None, 0, 0, 0, reason, len(reason)), 1
            )
            self.assertFalse(lib.csim_week_pending(world))
        finally:
            lib.csim_free(world)

    def test_demand_queue_orders_due_times_and_discards_unavailable_destinations(self):
        lib = self.lib
        lib.csim_new.restype = ctypes.c_void_p
        lib.csim_add_station.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
        ]
        lib.csim_queue_passenger.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.csim_tick.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.csim_queue_count.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        world = lib.csim_new()
        try:
            lib.csim_add_station(world, 0, 0, 1)
            lib.csim_add_station(world, 100, 0, 2)
            for due, station, destination in (
                (50, 0, 2),
                (10, 1, 1),
                (10, 0, 2),
                (10, 0, 3),
            ):
                self.assertEqual(
                    lib.csim_queue_passenger(world, due, station, destination), 0
                )
            lib.csim_tick(world, 10)
            self.assertEqual(lib.csim_queue_count(world, 0, 0), 1)
            self.assertEqual(lib.csim_queue_count(world, 1, 0), 1)
            lib.csim_tick(world, 40)
            self.assertEqual(lib.csim_queue_count(world, 0, 2), 2)
        finally:
            lib.csim_free(world)

    def test_native_binary_runs_without_a_python_interpreter(self):
        binary = ROOT / "csim/build/native-smoke"
        results = []
        for _ in range(2):
            result = subprocess.run(
                [str(binary), "300"],
                capture_output=True,
                text=True,
                timeout=10,
                env={"PATH": "/usr/bin:/bin"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(result.stdout)
            self.assertEqual(row["target_preset"], 12)
            self.assertGreater(row["time_ms"], 0)
            del row["cpu_seconds"]
            results.append(row)
        self.assertEqual(results[0], results[1])
        invalid = subprocess.run([str(binary), "-1"], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("seed '-1'", invalid.stderr)

    def test_native_overcrowding_has_grace_and_hourly_expiry(self):
        lib = self.lib
        lib.csim_add_passenger.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.csim_tick.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.csim_game_over.argtypes = [ctypes.c_void_p]
        lib.csim_time_ms.argtypes = [ctypes.c_void_p]
        lib.csim_time_ms.restype = ctypes.c_long
        reason = ctypes.create_string_buffer(384)
        world = lib.csim_native_new(300, reason, len(reason))
        self.assertTrue(world, reason.value.decode())
        try:
            destination = 1 if self.plan(300)[0][2] != 1 else 2
            for _ in range(7):
                self.assertEqual(lib.csim_add_passenger(world, 0, destination), 0)
            for _ in range(45000 // 10):
                lib.csim_tick(world, 10)
            self.assertFalse(
                lib.csim_game_over(world), "native timer must retain its 2-second grace"
            )
            while not lib.csim_game_over(world) and lib.csim_time_ms(world) < 50000:
                lib.csim_tick(world, 10)
            self.assertTrue(lib.csim_game_over(world))
            self.assertGreaterEqual(lib.csim_time_ms(world), 47000)
            self.assertLessEqual(lib.csim_time_ms(world), 48000)
        finally:
            lib.csim_free(world)

    def plan(self, seed):
        reason = ctypes.create_string_buffer(384)
        world = self.lib.csim_native_new(seed, reason, len(reason))
        self.assertTrue(world, reason.value.decode())
        try:
            rows = []
            for index in range(128):
                x, y, shape, step = (
                    ctypes.c_double(),
                    ctypes.c_double(),
                    ctypes.c_int(),
                    ctypes.c_int(),
                )
                self.assertEqual(
                    self.lib.csim_native_station_plan(
                        world,
                        index,
                        ctypes.byref(x),
                        ctypes.byref(y),
                        ctypes.byref(shape),
                        ctypes.byref(step),
                    ),
                    0,
                )
                rows.append((x.value, y.value, shape.value, step.value))
            return rows
        finally:
            self.lib.csim_free(world)

    def test_native_plans_are_repeatable_separated_and_open_in_order(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                rows = self.plan(seed)
                self.assertEqual(rows, self.plan(seed))
                self.assertEqual(sorted(r[2] for r in rows[:3]), [1, 2, 3])
                self.assertEqual([r[3] for r in rows], sorted(r[3] for r in rows))
                for i, a in enumerate(rows):
                    for b in rows[:i]:
                        self.assertGreaterEqual(
                            (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2, 10000
                        )
        self.assertNotEqual(self.plan(300), self.plan(301))
