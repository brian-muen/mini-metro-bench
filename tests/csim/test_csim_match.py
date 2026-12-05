"""The four C behaviors that have to match a Python game.

A passenger changes lines. A hop is the driven octilinear polyline, and the
train brakes into a stop. Removing a line lets riders off where the train is.
"""

import ctypes
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../csim")

from config import passenger_color, passenger_size, station_color, station_size
from entity.passenger import Passenger
from env import MiniMetroEnv
from geometry.type import ShapeType
from utils import get_shape_from_type

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "csim" / "build" / "libcsim.so"
DT = 20
CREATE = 1
REMOVE = 3
ASSIGN = 4


def _load():
    compiled = subprocess.run(
        ["make", "-C", str(ROOT / "csim")],
        check=False,
        capture_output=True,
        text=True,
    )
    if compiled.returncode != 0:
        detail = (compiled.stderr or compiled.stdout or "").strip()
        raise AssertionError(f"make -C csim failed ({compiled.returncode}): {detail}")
    library = ctypes.CDLL(str(LIBRARY))
    library.csim_new.restype = ctypes.c_void_p
    library.csim_free.argtypes = [ctypes.c_void_p]
    library.csim_add_station.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
    ]
    library.csim_add_station.restype = ctypes.c_int
    library.csim_add_passenger.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.csim_add_passenger.restype = ctypes.c_int
    library.csim_act.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    library.csim_act.restype = ctypes.c_int
    library.csim_tick.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.csim_deliveries.argtypes = [ctypes.c_void_p]
    library.csim_deliveries.restype = ctypes.c_int
    library.csim_waiting.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.csim_waiting.restype = ctypes.c_int
    library.csim_time_ms.argtypes = [ctypes.c_void_p]
    library.csim_time_ms.restype = ctypes.c_long
    library.csim_train_count.argtypes = [ctypes.c_void_p]
    library.csim_train_count.restype = ctypes.c_int
    library.csim_train_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.csim_train_at.restype = ctypes.c_int
    library.csim_train_alight.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.csim_train_alight.restype = ctypes.c_int
    return library


def _shape(shape):
    return int(shape.value)


def _act(library, world, kind, stations, path_index, loop):
    count = len(stations)
    raw = (ctypes.c_int * count)(*stations) if count else None
    reason = ctypes.create_string_buffer(240)
    accepted = library.csim_act(
        world, kind, raw, count, path_index, loop, reason, len(reason)
    )
    text = reason.value.decode()
    if not text:
        raise AssertionError(f"kind {kind} returned no reason")
    return bool(accepted), text


def _python(stations, lines, passengers):
    env = MiniMetroEnv(rules_preset="mm-current-6", dt_ms=DT)
    env.reset(seed=1)
    mediator = env.mediator
    for index, (x, y, shape) in enumerate(stations):
        station = mediator.stations[index]
        station.position.left = x
        station.position.top = y
        station.shape = get_shape_from_type(shape, station_color, station_size)
    for route in lines:
        created = env.step(
            {"type": "create_path", "stations": list(route), "loop": False}, dt_ms=0
        )
        if not created[3]["action_ok"]:
            raise AssertionError(created[3].get("rejection"))
    for index in range(len(lines)):
        assigned = env.step({"type": "assign_locomotive", "path_index": index}, dt_ms=0)
        if not assigned[3]["action_ok"]:
            raise AssertionError(assigned[3].get("rejection"))
    mediator.spawn_passengers = lambda: None
    for station_index, shape in passengers:
        passenger = Passenger(
            get_shape_from_type(shape, passenger_color, passenger_size)
        )
        mediator.stations[station_index].passengers.append(passenger)
        mediator.passengers.append(passenger)
    return env


def _c(library, stations, lines, passengers):
    world = library.csim_new()
    for x, y, shape in stations:
        if library.csim_add_station(world, x, y, _shape(shape)) < 0:
            raise AssertionError(f"station {(x, y, shape)} was rejected")
    for route in lines:
        ok, reason = _act(library, world, CREATE, list(route), -1, 0)
        if not ok:
            raise AssertionError(reason)
    for index in range(len(lines)):
        ok, reason = _act(library, world, ASSIGN, [], index, 0)
        if not ok:
            raise AssertionError(reason)
    for station_index, shape in passengers:
        if library.csim_add_passenger(world, station_index, _shape(shape)) != 0:
            raise AssertionError(f"passenger at {station_index} was rejected")
    return world


def _nearest_station(metro):
    segment = metro.current_segment
    if metro.current_station is not None:
        return metro.current_station
    if segment is None or segment.start_station is None or segment.end_station is None:
        return None
    position = metro.position
    start = segment.segment_start
    end = segment.segment_end
    to_start = (position.left - start.left) ** 2 + (position.top - start.top) ** 2
    to_end = (position.left - end.left) ** 2 + (position.top - end.top) ** 2
    return segment.start_station if to_start <= to_end else segment.end_station


class TestCsimMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _load()

    def test_a_passenger_changes_lines(self):
        stations = (
            (100.0, 400.0, ShapeType.CIRCLE),
            (700.0, 400.0, ShapeType.TRIANGLE),
            (700.0, 1100.0, ShapeType.RECT),
        )
        lines = ((0, 1), (1, 2))
        passengers = ((0, ShapeType.RECT),)
        env = _python(stations, lines, passengers)
        world = _c(self.lib, stations, lines, passengers)
        try:
            for _ in range(180000 // DT):
                env.step_noop(DT)
                self.lib.csim_tick(world, DT)
            python_deliveries = env.mediator.deliveries
            c_deliveries = self.lib.csim_deliveries(world)
            self.assertEqual(
                python_deliveries,
                1,
                f"Python delivered {python_deliveries}, so the transfer fixture is wrong",
            )
            self.assertEqual(
                c_deliveries,
                python_deliveries,
                f"C delivered {c_deliveries} and Python {python_deliveries}",
            )
        finally:
            self.lib.csim_free(world)

    def test_a_bent_hop_boards_when_python_does(self):
        stations = (
            (100.0, 100.0, ShapeType.CIRCLE),
            (900.0, 350.0, ShapeType.TRIANGLE),
        )
        lines = ((0, 1),)
        passengers = ((1, ShapeType.CIRCLE),)
        env = _python(stations, lines, passengers)
        world = _c(self.lib, stations, lines, passengers)
        try:
            python_at = None
            c_at = None
            for _ in range(120000 // DT):
                if python_at is None:
                    env.step_noop(DT)
                    if len(env.mediator.stations[1].passengers) == 0:
                        python_at = env.mediator.time_ms
                if c_at is None:
                    self.lib.csim_tick(world, DT)
                    if self.lib.csim_waiting(world, 1) == 0:
                        c_at = self.lib.csim_time_ms(world)
                if python_at is not None and c_at is not None:
                    break
            self.assertIsNotNone(python_at, "Python never boarded the far station")
            self.assertIsNotNone(c_at, "C never boarded the far station")
            self.assertLessEqual(
                abs(c_at - python_at),
                DT,
                f"C boarded at {c_at} ms and Python at {python_at} ms",
            )
        finally:
            self.lib.csim_free(world)

    def test_removing_a_line_drops_riders_where_the_train_is(self):
        stations = (
            (100.0, 400.0, ShapeType.CIRCLE),
            (2100.0, 400.0, ShapeType.TRIANGLE),
        )
        lines = ((0, 1),)
        passengers = ((0, ShapeType.TRIANGLE),)
        env = _python(stations, lines, passengers)
        world = _c(self.lib, stations, lines, passengers)
        try:
            python_removed = False
            c_removed = False
            for _ in range(180000 // DT):
                if not python_removed:
                    path = env.mediator.paths[0]
                    metro = path.metros[0]
                    station = _nearest_station(metro)
                    if (
                        metro.passengers
                        and metro.current_station is None
                        and station is env.mediator.stations[1]
                    ):
                        removed = env.step(
                            {"type": "remove_path", "path_index": 0}, dt_ms=0
                        )
                        self.assertTrue(
                            removed[3]["action_ok"], removed[3].get("rejection")
                        )
                        python_removed = True
                    else:
                        env.step_noop(DT)
                if not c_removed:
                    riders = ctypes.c_int()
                    line = ctypes.c_int()
                    leaving = ctypes.c_int()
                    carriages = ctypes.c_int()
                    self.lib.csim_train_at(
                        world,
                        0,
                        ctypes.byref(line),
                        ctypes.byref(riders),
                        ctypes.byref(leaving),
                        ctypes.byref(carriages),
                    )
                    alight = self.lib.csim_train_alight(world, 0)
                    if (
                        riders.value > 0
                        and alight == 1
                        and self.lib.csim_deliveries(world) == 0
                    ):
                        ok, reason = _act(self.lib, world, REMOVE, [], 0, 0)
                        self.assertTrue(ok, reason)
                        c_removed = True
                    else:
                        self.lib.csim_tick(world, DT)
                if python_removed and c_removed:
                    break
            self.assertTrue(
                python_removed, "Python train never rode nearer the far station"
            )
            self.assertTrue(c_removed, "C train never rode nearer the far station")
            self.assertEqual(self.lib.csim_deliveries(world), env.mediator.deliveries)
            self.assertEqual(
                self.lib.csim_waiting(world, 0),
                len(env.mediator.stations[0].passengers),
            )
            self.assertEqual(
                self.lib.csim_waiting(world, 1),
                len(env.mediator.stations[1].passengers),
            )
        finally:
            self.lib.csim_free(world)


if __name__ == "__main__":
    unittest.main()
