"""A scripted line in csim stays close to the Python game, and both are timed."""

import ctypes
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from config import passenger_color, passenger_size, station_color, station_size
from entity.passenger import Passenger
from env import MiniMetroEnv
from geometry.type import ShapeType
from utils import get_shape_from_type

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "csim" / "build" / "libcsim.so"
DT = 20
SHAPES = (ShapeType.CIRCLE, ShapeType.TRIANGLE, ShapeType.RECT)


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
    library.csim_add_line.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    library.csim_add_line.restype = ctypes.c_int
    library.csim_add_train.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.csim_add_train.restype = ctypes.c_int
    library.csim_add_passenger.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.csim_add_passenger.restype = ctypes.c_int
    library.csim_tick.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.csim_deliveries.argtypes = [ctypes.c_void_p]
    library.csim_deliveries.restype = ctypes.c_int
    library.csim_game_over.argtypes = [ctypes.c_void_p]
    library.csim_game_over.restype = ctypes.c_int
    library.csim_time_ms.argtypes = [ctypes.c_void_p]
    library.csim_time_ms.restype = ctypes.c_long
    return library


def _shape_number(shape):
    return int(shape.value)


def _play_python(passengers, duration_ms):
    env = MiniMetroEnv(rules_preset="mm-current-6", dt_ms=DT)
    env.reset(seed=1)
    mediator = env.mediator
    for index, shape in enumerate(SHAPES):
        station = mediator.stations[index]
        station.position.left = 100.0 + 500.0 * index
        station.position.top = 400.0
        station.shape = get_shape_from_type(shape, station_color, station_size)
    created = env.step(
        {"type": "create_path", "stations": [0, 1, 2], "loop": False}, dt_ms=0
    )
    assigned = env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
    if not created[3]["action_ok"] or not assigned[3]["action_ok"]:
        raise AssertionError(
            f"the line was not built ({created[3].get('rejection')!r}, "
            f"{assigned[3].get('rejection')!r})"
        )
    mediator.spawn_passengers = lambda: None
    for station_index, shape in passengers:
        passenger = Passenger(
            get_shape_from_type(shape, passenger_color, passenger_size)
        )
        mediator.stations[station_index].passengers.append(passenger)
        mediator.passengers.append(passenger)
    path = mediator.paths[0]
    points = []
    for segment in path.segments:
        for index, point in enumerate(segment.polyline):
            if points and index == 0:
                continue
            points.extend((point.left, point.top))
    started = time.perf_counter()
    steps = duration_ms // DT
    for _ in range(steps):
        env.step_noop(DT)
    elapsed = time.perf_counter() - started
    return {
        "deliveries": mediator.deliveries,
        "game_over": bool(mediator.is_game_over),
        "time_ms": mediator.time_ms,
        "wall_s": elapsed,
        "points": points,
    }


def _play_c(library, passengers, points, duration_ms):
    world = library.csim_new()
    indexes = (ctypes.c_int * 3)()
    for index, shape in enumerate(SHAPES):
        indexes[index] = library.csim_add_station(
            world, 100.0 + 500.0 * index, 400.0, _shape_number(shape)
        )
        if indexes[index] < 0:
            raise AssertionError(f"station {index} was rejected")
    xy = (ctypes.c_double * len(points))(*points)
    if library.csim_add_line(world, indexes, 3, xy, len(points) // 2) < 0:
        raise AssertionError(f"line was rejected for polyline {points}")
    if library.csim_add_train(world, 0) < 0:
        raise AssertionError("train was rejected")
    for station_index, shape in passengers:
        if library.csim_add_passenger(world, station_index, _shape_number(shape)) != 0:
            raise AssertionError(
                f"passenger at station {station_index} bound for {shape} was rejected"
            )
    started = time.perf_counter()
    for _ in range(duration_ms // DT):
        library.csim_tick(world, DT)
    elapsed = time.perf_counter() - started
    result = {
        "deliveries": library.csim_deliveries(world),
        "game_over": bool(library.csim_game_over(world)),
        "time_ms": library.csim_time_ms(world),
        "wall_s": elapsed,
    }
    library.csim_free(world)
    return result


class TestCsimGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _load()

    def test_unserved_passengers_end_the_game(self):
        passengers = [(0, ShapeType.WEDGE)] * 7
        python = _play_python(passengers, 45000)
        c_game = _play_c(self.lib, passengers, python["points"], 45000)
        self.assertTrue(
            python["game_over"],
            f"Python did not end after 45 s ({python['deliveries']} deliveries)",
        )
        self.assertTrue(
            c_game["game_over"],
            f"C did not end after 45 s ({c_game['deliveries']} deliveries)",
        )
        self.assertEqual(c_game["deliveries"], python["deliveries"])

    def test_a_line_delivers_a_similar_number(self):
        passengers = [
            (0, ShapeType.TRIANGLE),
            (0, ShapeType.TRIANGLE),
            (0, ShapeType.RECT),
            (1, ShapeType.RECT),
            (1, ShapeType.CIRCLE),
            (2, ShapeType.CIRCLE),
        ]
        python = _play_python(passengers, 60000)
        c_game = _play_c(self.lib, passengers, python["points"], 60000)
        self.assertFalse(python["game_over"])
        self.assertFalse(c_game["game_over"])
        self.assertGreater(python["deliveries"], 0, "Python delivered nobody")
        gap = abs(c_game["deliveries"] - python["deliveries"])
        allowed = max(2, python["deliveries"] // 4)
        self.assertLessEqual(
            gap,
            allowed,
            f"C delivered {c_game['deliveries']} and Python {python['deliveries']} "
            f"in 60 s (C {c_game['wall_s']:.4f} s, Python {python['wall_s']:.4f} s)",
        )
        print(
            f"\n60s scripted line: C {c_game['deliveries']} in {c_game['wall_s']:.4f}s, "
            f"Python {python['deliveries']} in {python['wall_s']:.4f}s"
        )


if __name__ == "__main__":
    unittest.main()
