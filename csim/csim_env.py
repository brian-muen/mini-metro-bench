"""The training game. Reset, time, demand, offers and actions stay in C.

This is the mm-current-12 world from ``csim_native_new``, or mini-metro-env (a new line
gets a free train) from ``csim_native_new_rules``. It does not import the
Python game.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "csim" / "build" / "libcsim.so"
REVISION = "csim-london-v1"
_KIND = {
    "noop": 0,
    "create_path": 1,
    "replace_path": 2,
    "remove_path": 3,
    "assign_locomotive": 4,
    "unassign_locomotive": 5,
    "choose_offer": 6,
    "place_interchange": 7,
    "cancel_unassignment": 8,
    "attach_carriage": 9,
    "detach_carriage": 10,
}
_OFFER = {
    0: ("new_line", "New Line"),
    2: ("carriage", "+1 Carriage"),
    3: ("tunnel", "+1 Tunnel"),
    4: ("interchange", "Interchange"),
}


def _load():
    override = os.environ.get("CSIM_LIBRARY")
    if override:
        # A separately built library (e.g. an experimental build); skip make.
        lib = ctypes.CDLL(override)
        return _bind(lib)
    compiled = subprocess.run(
        ["make", "-C", str(ROOT / "csim")],
        check=False,
        capture_output=True,
        text=True,
    )
    if compiled.returncode != 0:
        detail = (compiled.stderr or compiled.stdout or "").strip()
        raise RuntimeError(f"make -C csim failed ({compiled.returncode}): {detail}")
    lib = ctypes.CDLL(str(LIBRARY))
    return _bind(lib)


def _bind(lib):
    if hasattr(lib, "csim_native_reseed_schedule"):
        lib.csim_native_reseed_schedule.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.csim_native_reseed_schedule.restype = ctypes.c_int
    lib.csim_native_new.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_int]
    lib.csim_native_new.restype = ctypes.c_void_p
    lib.csim_native_new_rules.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.csim_native_new_rules.restype = ctypes.c_void_p
    lib.csim_clone.argtypes = [ctypes.c_void_p]
    lib.csim_clone.restype = ctypes.c_void_p
    lib.csim_reseed.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
    lib.csim_reseed.restype = None
    lib.csim_free.argtypes = [ctypes.c_void_p]
    lib.csim_set_week_steps.argtypes = [ctypes.c_void_p, ctypes.c_int]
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
    lib.csim_act.restype = ctypes.c_int
    lib.csim_coast.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.csim_coast.restype = ctypes.c_int
    lib.csim_native_bounds.argtypes = [ctypes.c_long, ctypes.POINTER(ctypes.c_double)]
    lib.csim_native_offer_kind.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.csim_native_offer_kind.restype = ctypes.c_int
    for name, restype in (
        ("csim_station_count", ctypes.c_int),
        ("csim_line_count", ctypes.c_int),
        ("csim_train_count", ctypes.c_int),
        ("csim_deliveries", ctypes.c_int),
        ("csim_game_over", ctypes.c_int),
        ("csim_station_interchange", ctypes.c_int),
        ("csim_queue_count", ctypes.c_int),
        ("csim_station_at", ctypes.c_int),
        ("csim_line_at", ctypes.c_int),
        ("csim_train_at", ctypes.c_int),
    ):
        getattr(lib, name).restype = restype
    lib.csim_time_ms.argtypes = [ctypes.c_void_p]
    lib.csim_time_ms.restype = ctypes.c_long
    lib.csim_station_count.argtypes = [ctypes.c_void_p]
    lib.csim_line_count.argtypes = [ctypes.c_void_p]
    lib.csim_train_count.argtypes = [ctypes.c_void_p]
    lib.csim_deliveries.argtypes = [ctypes.c_void_p]
    lib.csim_game_over.argtypes = [ctypes.c_void_p]
    lib.csim_week_pending.argtypes = [ctypes.c_void_p]
    lib.csim_week_pending.restype = ctypes.c_int
    lib.csim_station_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.csim_station_interchange.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.csim_queue_count.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.csim_line_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.csim_train_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.csim_train_position.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.csim_train_position.restype = ctypes.c_int
    lib.csim_native_fleet_act.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.csim_native_fleet_act.restype = ctypes.c_int
    lib.csim_fleet_at.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_int)] * 5
    lib.csim_resources.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_int)] * 4
    return lib


# Preset name to the C world's native rules number (csim_native_new_rules). mm-current-13
# is mini-metro-env's name before 2026-11-21, kept so old callers still work.
_NATIVE_RULES = {"mm-current-12": 12, "mini-metro-env": 13, "mm-current-13": 13}


class CsimEnv:
    """One native mm-current-12 (or mini-metro-env) game. ``coast`` advances time; ``step`` does not."""

    def __init__(self, rules_preset="mm-current-12"):
        if rules_preset not in (None, *_NATIVE_RULES):
            raise ValueError(
                f"rules_preset={rules_preset!r} is not this environment. "
                "CsimEnv plays mm-current-12 or mini-metro-env in C; older presets "
                "run only in the Python game (src/env.py MiniMetroEnv)."
            )
        self.rules_preset = rules_preset or "mm-current-12"
        self.lib = _load()
        self.world = None

    def close(self):
        if self.world is not None:
            self.lib.csim_free(self.world)
            self.world = None

    def reset(self, seed):
        self.close()
        reason = ctypes.create_string_buffer(512)
        rules = _NATIVE_RULES[self.rules_preset]
        self.world = self.lib.csim_native_new_rules(
            int(seed), rules, reason, len(reason)
        )
        if not self.world:
            detail = reason.value.decode() or "csim_native_new_rules returned no world"
            raise RuntimeError(
                f"native reset failed for seed {seed}: {detail}. "
                "Pass a non-negative seed the C world can place."
            )
        return self.observe()

    def fork(self):
        if self.world is None:
            raise RuntimeError("reset the game before forking it")
        other = CsimEnv.__new__(CsimEnv)
        other.rules_preset = self.rules_preset
        other.lib = self.lib
        other.world = self.lib.csim_clone(self.world)
        if not other.world:
            raise RuntimeError(
                "could not clone the native world; the copy allocates queues, "
                "trains and held routes, so retry after freeing other games"
            )
        return other

    def _ensure_week(self):
        """Offers are drawn in C when the week holds. Nothing to copy across."""

    def placement_bounds(self):
        bounds = (ctypes.c_double * 4)()
        self.lib.csim_native_bounds(self.lib.csim_time_ms(self.world), bounds)
        return tuple(bounds)

    def offer_codes(self):
        codes = []
        for index in range(2):
            kind = self.lib.csim_native_offer_kind(self.world, index)
            if kind < 0:
                break
            codes.append(kind)
        return codes

    def coast(self, budget_ms, step_index):
        if budget_ms < 0:
            raise ValueError(f"budget_ms must be >= 0, got {budget_ms}")
        if self.world is None:
            raise RuntimeError("reset the game before coasting")
        budget = ctypes.c_int(budget_ms)
        step = ctypes.c_int(step_index)
        status = self.lib.csim_coast(
            self.world, ctypes.byref(budget), ctypes.byref(step)
        )
        return budget.value, step.value, status

    def _fleet(self):
        values = [ctypes.c_int() for _ in range(5)]
        self.lib.csim_fleet_at(self.world, *[ctypes.byref(value) for value in values])
        return tuple(value.value for value in values)

    def _resources(self):
        values = [ctypes.c_int() for _ in range(4)]
        self.lib.csim_resources(self.world, *[ctypes.byref(value) for value in values])
        carriages, banked, pending, week = (value.value for value in values)
        return carriages, banked, bool(pending), week

    def graph(self):
        from csim_graph import build_native_graph

        return build_native_graph(self)

    def observe(self):
        lib = self.lib
        world = self.world
        stations = []
        passengers = []
        next_id = 0
        for index in range(lib.csim_station_count(world)):
            x, y = ctypes.c_double(), ctypes.c_double()
            shape, waiting, crowd = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            lib.csim_station_at(
                world,
                index,
                ctypes.byref(x),
                ctypes.byref(y),
                ctypes.byref(shape),
                ctypes.byref(waiting),
                ctypes.byref(crowd),
            )
            stations.append(
                {
                    "id": index,
                    "position": (x.value, y.value),
                    "shape_type": shape.value,
                    "passenger_count": waiting.value,
                    "overcrowding_ms": crowd.value,
                    "is_interchange": bool(lib.csim_station_interchange(world, index)),
                }
            )
            for dest in range(1, 9):
                count = lib.csim_queue_count(world, index, dest)
                for _ in range(count):
                    passengers.append(
                        {
                            "id": next_id,
                            "destination_shape_type": dest,
                            "location": ("station", index),
                        }
                    )
                    next_id += 1
        paths = []
        for index in range(lib.csim_line_count(world)):
            raw = (ctypes.c_int * 128)()
            count, loop, trains, riders = (ctypes.c_int() for _ in range(4))
            lib.csim_line_at(
                world,
                index,
                raw,
                128,
                ctypes.byref(count),
                ctypes.byref(loop),
                ctypes.byref(trains),
                ctypes.byref(riders),
            )
            paths.append(
                {
                    "id": index,
                    "station_ids": list(raw[: count.value]),
                    "is_looped": bool(loop.value),
                }
            )
        metros = []
        for index in range(lib.csim_train_count(world)):
            line, riders, leaving, carriages = (ctypes.c_int() for _ in range(4))
            lib.csim_train_at(
                world,
                index,
                ctypes.byref(line),
                ctypes.byref(riders),
                ctypes.byref(leaving),
                ctypes.byref(carriages),
            )
            ids = list(range(next_id, next_id + riders.value))
            next_id += riders.value
            for pid in ids:
                passengers.append(
                    {
                        "id": pid,
                        "destination_shape_type": 1,
                        "location": ("metro", index),
                    }
                )
            metros.append(
                {
                    "id": index,
                    "path_id": line.value,
                    "position": self._train_position(index),
                    "passenger_ids": ids,
                    "unassignment_queued": bool(leaving.value),
                    "capacity": 6 * (1 + carriages.value),
                    "carriage_ids": list(range(carriages.value)),
                }
            )
        for path in paths:
            path["metro_ids"] = [
                m["id"] for m in metros if m["path_id"] == path["id"]
            ]
        total, available, per_line, unlocked, max_lines = self._fleet()
        carriages, banked, pending, week = self._resources()
        offers = []
        if pending:
            for index, kind in enumerate(self.offer_codes()):
                name, label = _OFFER.get(kind, (f"kind-{kind}", f"kind {kind}"))
                offers.append({"index": index, "kind": name, "label": label})
        return {
            "structured": {
                "simulator_revision": REVISION,
                "stations": stations,
                "passengers": passengers,
                "paths": paths,
                "metros": metros,
                "overcrowding": {"threshold": 6, "limit_ms": 45000},
                "fleet": {
                    "locomotives_total": total,
                    "locomotives_available": available,
                    "carriages_total": carriages
                    + sum(len(m["carriage_ids"]) for m in metros),
                    "carriages_available": carriages,
                },
                "line_limits": {
                    "unlocked": unlocked,
                    "max": max_lines,
                    "locomotives_per_line": None if per_line == 0 else per_line,
                },
                "weekly": {
                    "week_index": week,
                    "pending": pending,
                    "offers": offers,
                    "interchange": {"inventory": banked},
                },
                "time_ms": lib.csim_time_ms(world),
                "world": {"placement_bounds": self.placement_bounds()},
                "deliveries": lib.csim_deliveries(world),
                "is_game_over": bool(lib.csim_game_over(world)),
                "index": {
                    "station_id_to_index": {
                        station["id"]: i for i, station in enumerate(stations)
                    },
                    "path_id_to_index": {path["id"]: i for i, path in enumerate(paths)},
                    "metro_id_to_index": {
                        metro["id"]: i for i, metro in enumerate(metros)
                    },
                },
            }
        }

    def _train_position(self, index):
        tx, ty = ctypes.c_double(), ctypes.c_double()
        if self.lib.csim_train_position(
            self.world, index, ctypes.byref(tx), ctypes.byref(ty)
        ):
            return (tx.value, ty.value)
        return None

    def _act(self, kind, stations, path_index, loop):
        count = len(stations)
        raw = (ctypes.c_int * count)(*stations) if count else None
        reason = ctypes.create_string_buffer(240)
        accepted = self.lib.csim_act(
            self.world, kind, raw, count, path_index, loop, reason, len(reason)
        )
        return bool(accepted), reason.value.decode()

    def _fleet_act(
        self, kind, source_path, train_index, target_path, hop, at, has_drop=1
    ):
        reason = ctypes.create_string_buffer(240)
        accepted = self.lib.csim_native_fleet_act(
            self.world,
            kind,
            source_path,
            train_index,
            target_path,
            hop,
            float(at),
            has_drop,
            reason,
            len(reason),
        )
        return bool(accepted), reason.value.decode()

    def step(self, action=None, dt_ms=0, *, observe=True):
        if self.world is None:
            raise RuntimeError("reset the game before stepping")
        if action is None:
            action = {"type": "noop"}
        done = bool(self.lib.csim_game_over(self.world))

        def finish(ok, rejection=None):
            info = {"action_ok": ok}
            if rejection:
                info["rejection"] = rejection
            return (self.observe() if observe else None), 0, done, info

        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            return finish(
                False,
                f"an action must be a dict with a string type, got {action!r}",
            )
        if dt_ms not in (0, None):
            raise ValueError(
                f"CsimEnv.step advances no time; coast separately. dt_ms was {dt_ms!r}"
            )
        kind_name = action["type"]
        if kind_name in ("move_locomotive", "move_carriage"):
            path_index = action.get("path_index", -1)
            train_index = action.get("train_index", -1)
            to_path_index = action.get("to_path_index", -1)
            to_hop_index = action.get("to_hop_index", -1)
            at = action.get("at")
            if (
                type(path_index) is not int
                or type(train_index) is not int
                or type(to_path_index) is not int
                or type(to_hop_index) is not int
                or not isinstance(at, (int, float))
                or isinstance(at, bool)
            ):
                return finish(
                    False,
                    f"{kind_name} needs int path_index/train_index/to_path_index/to_hop_index and numeric at, got {action!r}",
                )
            accepted, reason = self._fleet_act(
                11 if kind_name == "move_locomotive" else 12,
                path_index,
                train_index,
                to_path_index,
                to_hop_index,
                at,
                has_drop=1,
            )
            return finish(accepted, None if accepted else reason)
        kind = _KIND.get(kind_name)
        if kind is None:
            return finish(False, f"unknown action type {kind_name!r}")
        if kind_name == "choose_offer":
            path_index = action.get("offer_index", -1)
        elif kind_name == "place_interchange":
            path_index = action.get("station_index", -1)
        else:
            path_index = action.get("path_index", -1)
        if type(path_index) is not int:
            path_index = -1
        accepted, reason = self._act(
            kind,
            list(action.get("stations") or []),
            path_index,
            1 if action.get("loop") is True else 0,
        )
        return finish(accepted, None if accepted else reason)
