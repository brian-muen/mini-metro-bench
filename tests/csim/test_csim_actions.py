"""The same edits in C and Python: acceptance, the next decision, then a timed game.

London daily spawn stays off on both sides. Every station and the passengers
already waiting after reset are copied into C. Weekly offers are not pending.
"""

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
PASSENGERS = (
    (0, ShapeType.TRIANGLE),
    (0, ShapeType.TRIANGLE),
    (0, ShapeType.RECT),
    (1, ShapeType.RECT),
    (1, ShapeType.CIRCLE),
    (2, ShapeType.CIRCLE),
)
CREATE = 1
REPLACE = 2
REMOVE = 3
ASSIGN = 4
UNASSIGN = 5
CHOOSE = 6
INTERCHANGE = 7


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
    library.csim_schedule_station.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.csim_schedule_station.restype = ctypes.c_int
    library.csim_add_passenger.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.csim_add_passenger.restype = ctypes.c_int
    library.csim_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.csim_tick.argtypes = [ctypes.c_void_p, ctypes.c_int]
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
    library.csim_station_count.argtypes = [ctypes.c_void_p]
    library.csim_station_count.restype = ctypes.c_int
    library.csim_station_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.csim_station_at.restype = ctypes.c_int
    library.csim_line_count.argtypes = [ctypes.c_void_p]
    library.csim_line_count.restype = ctypes.c_int
    library.csim_line_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.csim_line_at.restype = ctypes.c_int
    library.csim_fleet_at.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.csim_deliveries.argtypes = [ctypes.c_void_p]
    library.csim_deliveries.restype = ctypes.c_int
    library.csim_game_over.argtypes = [ctypes.c_void_p]
    library.csim_game_over.restype = ctypes.c_int
    library.csim_time_ms.argtypes = [ctypes.c_void_p]
    library.csim_time_ms.restype = ctypes.c_long
    return library


def _open_python():
    env = MiniMetroEnv(rules_preset="mm-current-6", dt_ms=DT)
    env.reset(seed=1)
    mediator = env.mediator
    for index, shape in enumerate(SHAPES):
        station = mediator.stations[index]
        station.position.left = 100.0 + 500.0 * index
        station.position.top = 400.0
        station.shape = get_shape_from_type(shape, station_color, station_size)
    mediator.spawn_passengers = lambda: None
    return env


def _open_c(library, env):
    world = library.csim_new()
    mediator = env.mediator
    active = len(mediator.stations)
    unlock = list(mediator.station_unlock_steps)
    if len(mediator.all_stations) != active + len(unlock):
        raise AssertionError(
            f"{len(mediator.all_stations)} stations but {active} open and "
            f"{len(unlock)} unlock times"
        )
    for index, station in enumerate(mediator.all_stations):
        shape = int(station.shape.type.value)
        if index < active:
            added = library.csim_add_station(
                world, station.position.left, station.position.top, shape
            )
        else:
            added = library.csim_schedule_station(
                world,
                station.position.left,
                station.position.top,
                shape,
                int(unlock[index - active]),
            )
        if added != index:
            raise AssertionError(f"station {index} landed at {added}")
        if index >= active:
            continue
        for passenger in station.passengers:
            dest = int(passenger.destination_shape.type.value)
            if library.csim_add_passenger(world, index, dest) != 0:
                raise AssertionError(f"passenger at station {index} was rejected")
    state = env.observe()["structured"]
    limits = state["line_limits"]
    per_line = limits["locomotives_per_line"]
    library.csim_configure(
        world,
        int(limits["unlocked"]),
        int(limits["max"]),
        int(state["fleet"]["locomotives_total"]),
        0 if per_line is None else int(per_line),
    )
    return world


def _python_decision(env):
    state = env.observe()["structured"]
    station_index = state["index"]["station_id_to_index"]
    stations = []
    for station in state["stations"]:
        stations.append(
            (
                round(station["position"][0], 3),
                round(station["position"][1], 3),
                int(getattr(station["shape_type"], "value", station["shape_type"])),
                station["passenger_count"],
                station["overcrowding_ms"],
            )
        )
    lines = []
    for path in state["paths"]:
        lines.append(
            (
                [station_index[station_id] for station_id in path["station_ids"]],
                bool(path["is_looped"]),
            )
        )
    fleet = state["fleet"]
    limits = state["line_limits"]
    return {
        "stations": stations,
        "lines": lines,
        "fleet_total": fleet["locomotives_total"],
        "fleet_available": fleet["locomotives_available"],
        "unlocked": limits["unlocked"],
        "max_lines": limits["max"],
        "per_line": limits["locomotives_per_line"],
        "deliveries": state["deliveries"],
        "game_over": bool(state["is_game_over"]),
        "time_ms": state["time_ms"],
    }


def _c_decision(library, world):
    stations = []
    for index in range(library.csim_station_count(world)):
        x = ctypes.c_double()
        y = ctypes.c_double()
        shape = ctypes.c_int()
        waiting = ctypes.c_int()
        crowd = ctypes.c_int()
        if (
            library.csim_station_at(
                world,
                index,
                ctypes.byref(x),
                ctypes.byref(y),
                ctypes.byref(shape),
                ctypes.byref(waiting),
                ctypes.byref(crowd),
            )
            != 0
        ):
            raise AssertionError(f"station {index} is missing")
        stations.append(
            (
                round(x.value, 3),
                round(y.value, 3),
                shape.value,
                waiting.value,
                crowd.value,
            )
        )
    lines = []
    for index in range(library.csim_line_count(world)):
        raw = (ctypes.c_int * 16)()
        count = ctypes.c_int()
        loop = ctypes.c_int()
        trains = ctypes.c_int()
        riders = ctypes.c_int()
        if (
            library.csim_line_at(
                world,
                index,
                raw,
                16,
                ctypes.byref(count),
                ctypes.byref(loop),
                ctypes.byref(trains),
                ctypes.byref(riders),
            )
            != 0
        ):
            raise AssertionError(f"line {index} is missing")
        lines.append((list(raw[: count.value]), bool(loop.value)))
    total = ctypes.c_int()
    available = ctypes.c_int()
    per_line = ctypes.c_int()
    unlocked = ctypes.c_int()
    max_lines = ctypes.c_int()
    library.csim_fleet_at(
        world,
        ctypes.byref(total),
        ctypes.byref(available),
        ctypes.byref(per_line),
        ctypes.byref(unlocked),
        ctypes.byref(max_lines),
    )
    return {
        "stations": stations,
        "lines": lines,
        "fleet_total": total.value,
        "fleet_available": available.value,
        "unlocked": unlocked.value,
        "max_lines": max_lines.value,
        "per_line": per_line.value,
        "deliveries": library.csim_deliveries(world),
        "game_over": bool(library.csim_game_over(world)),
        "time_ms": library.csim_time_ms(world),
    }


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


def _step(env, action):
    _obs, _reward, _done, info = env.step(action, dt_ms=0)
    return bool(info["action_ok"]), info.get("rejection")


class TestCsimActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _load()

    def test_edits_match_acceptance_and_the_next_decision(self):
        env = _open_python()
        world = _open_c(self.lib, env)
        script = (
            (
                "create",
                {"type": "create_path", "stations": [0, 1, 2], "loop": False},
                CREATE,
                [0, 1, 2],
                -1,
                0,
            ),
            (
                "replace",
                {
                    "type": "replace_path",
                    "path_index": 0,
                    "stations": [0, 2],
                    "loop": False,
                },
                REPLACE,
                [0, 2],
                0,
                0,
            ),
            (
                "restore",
                {
                    "type": "replace_path",
                    "path_index": 0,
                    "stations": [0, 1, 2],
                    "loop": False,
                },
                REPLACE,
                [0, 1, 2],
                0,
                0,
            ),
            (
                "one station",
                {"type": "create_path", "stations": [0], "loop": False},
                CREATE,
                [0],
                -1,
                0,
            ),
            (
                "assign",
                {"type": "assign_locomotive", "path_index": 0},
                ASSIGN,
                [],
                0,
                0,
            ),
            (
                "assign",
                {"type": "assign_locomotive", "path_index": 0},
                ASSIGN,
                [],
                0,
                0,
            ),
            (
                "assign",
                {"type": "assign_locomotive", "path_index": 0},
                ASSIGN,
                [],
                0,
                0,
            ),
            (
                "no locomotive",
                {"type": "assign_locomotive", "path_index": 0},
                ASSIGN,
                [],
                0,
                0,
            ),
            (
                "missing line",
                {"type": "remove_path", "path_index": 5},
                REMOVE,
                [],
                5,
                0,
            ),
            ("choose", {"type": "choose_offer", "offer_index": 0}, CHOOSE, [], -1, 0),
            (
                "interchange",
                {"type": "place_interchange", "station_index": 0},
                INTERCHANGE,
                [],
                -1,
                0,
            ),
            (
                "unassign",
                {"type": "unassign_locomotive", "path_index": 0},
                UNASSIGN,
                [],
                0,
                0,
            ),
            ("remove", {"type": "remove_path", "path_index": 0}, REMOVE, [], 0, 0),
        )
        try:
            for name, action, kind, stations, path_index, loop in script:
                c_ok, c_reason = _act(self.lib, world, kind, stations, path_index, loop)
                py_ok, py_reason = _step(env, action)
                self.assertEqual(
                    c_ok,
                    py_ok,
                    f"{name}: C {c_ok} ({c_reason}) Python {py_ok} ({py_reason})",
                )
                c_state = _c_decision(self.lib, world)
                py_state = _python_decision(env)
                self.assertEqual(
                    c_state,
                    py_state,
                    f"{name} left C {c_state} and Python {py_state}",
                )
        finally:
            self.lib.csim_free(world)

    def test_the_same_game_matches_and_is_timed(self):
        env = _open_python()
        world = _open_c(self.lib, env)
        try:
            for action, kind, stations, path_index in (
                (
                    {"type": "create_path", "stations": [0, 1, 2], "loop": False},
                    CREATE,
                    [0, 1, 2],
                    -1,
                ),
                ({"type": "assign_locomotive", "path_index": 0}, ASSIGN, [], 0),
            ):
                c_ok, c_reason = _act(self.lib, world, kind, stations, path_index, 0)
                py_ok, py_reason = _step(env, action)
                self.assertTrue(c_ok and py_ok, f"{c_reason} / {py_reason}")
            for station_index, shape in PASSENGERS:
                passenger = Passenger(
                    get_shape_from_type(shape, passenger_color, passenger_size)
                )
                env.mediator.stations[station_index].passengers.append(passenger)
                env.mediator.passengers.append(passenger)
                if (
                    self.lib.csim_add_passenger(world, station_index, int(shape.value))
                    != 0
                ):
                    raise AssertionError(f"passenger at {station_index} was rejected")
            duration_ms = 120000
            c_started = time.perf_counter()
            for _ in range(duration_ms // DT):
                self.lib.csim_tick(world, DT)
            c_elapsed = time.perf_counter() - c_started
            py_started = time.perf_counter()
            for _ in range(duration_ms // DT):
                env.step_noop(DT)
            py_elapsed = time.perf_counter() - py_started
            c_state = _c_decision(self.lib, world)
            py_state = _python_decision(env)
            self.assertEqual(c_state["game_over"], py_state["game_over"])
            self.assertEqual(c_state["time_ms"], py_state["time_ms"])
            self.assertEqual(c_state["lines"], py_state["lines"])
            self.assertEqual(c_state["fleet_available"], py_state["fleet_available"])
            self.assertEqual(
                c_state["deliveries"],
                py_state["deliveries"],
                f"C {c_state} Python {py_state}",
            )
            self.assertEqual(c_state["stations"], py_state["stations"])
            print(
                f"\n2min edited line: C {c_state['deliveries']} deliveries in "
                f"{c_elapsed:.4f}s, Python {py_state['deliveries']} in {py_elapsed:.4f}s"
            )
        finally:
            self.lib.csim_free(world)


if __name__ == "__main__":
    unittest.main()
