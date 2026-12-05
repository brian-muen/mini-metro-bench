"""The scored-edit vocabulary: enumeration, env actions and route decomposition."""

from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from rl.edit_actions import (
    Edit,
    EditConversionError,
    apply_route_edit,
    decompose_action,
    edit_action,
    enumerate_edits,
    route_edits,
)


def _env(seed: int = 5) -> MiniMetroEnv:
    env = MiniMetroEnv(rules_preset="mm-current-6")
    env.reset(seed=seed)
    for _ in range(100):
        env.step(None, dt_ms=100)
    return env


def _replay(old, old_loop, edits):
    route, loop = list(old), old_loop
    for edit in edits:
        route, loop = apply_route_edit(route, loop, edit)
    return route, loop


class TestRouteEdits(unittest.TestCase):
    def test_one_station_changes_are_one_edit(self):
        cases = {
            ("tail", (0, 1, 2), (0, 1, 2, 3)): Edit("extend", 0, 3, end="tail"),
            ("head", (0, 1, 2), (3, 0, 1, 2)): Edit("extend", 0, 3, end="head"),
            ("insert", (0, 1, 2), (0, 3, 1, 2)): Edit("insert", 0, 3, position=1),
            ("drop", (0, 1, 2), (0, 2)): Edit("drop", 0, position=1),
        }
        for (name, old, new), expected in cases.items():
            with self.subTest(name):
                self.assertEqual(route_edits(0, old, False, new, False), [expected])

    def test_loop_flag_changes(self):
        self.assertEqual(
            route_edits(2, [0, 1, 2], False, [0, 1, 2], True),
            [Edit("close_loop", line=2)],
        )
        self.assertEqual(
            route_edits(2, [0, 1, 2], True, [0, 1, 2], False),
            [Edit("open_loop", line=2)],
        )

    def test_any_redraw_reaches_its_target(self):
        rng = random.Random(7)
        for trial in range(400):
            stations = list(range(9))
            old = rng.sample(stations, rng.randint(2, 6))
            new = rng.sample(stations, rng.randint(2, 6))
            old_loop = len(old) >= 3 and rng.random() < 0.3
            new_loop = len(new) >= 3 and rng.random() < 0.3
            with self.subTest(trial=trial, old=old, new=new):
                try:
                    edits = route_edits(0, old, old_loop, new, new_loop)
                except EditConversionError as error:
                    self.assertIn("2-station line", str(error))
                    continue
                route, loop = _replay(old, old_loop, edits)
                self.assertEqual(loop, new_loop)
                if new_loop:  # a loop may be stored from any rotation
                    k = route.index(new[0])
                    route = route[k:] + route[:k]
                self.assertEqual(route, new)


class TestEnumeration(unittest.TestCase):
    def test_needs_line_limits(self):
        state = _env().observe()["structured"]
        del state["line_limits"]
        with self.assertRaisesRegex(ValueError, "line_limits"):
            enumerate_edits(state)

    def test_lists_creation_only_with_a_free_slot(self):
        env = _env()
        state = env.observe()["structured"]
        kinds = {edit.kind for edit in enumerate_edits(state)}
        self.assertEqual(kinds, {"create", "wait"})
        stations = len(state["stations"])
        self.assertEqual(len(enumerate_edits(state)), stations * (stations - 1) + 1)
        self.assertEqual(enumerate_edits(state)[-1], Edit("wait"))
        self.assertEqual(edit_action(Edit("wait"), state), {"type": "noop"})
        pairs = [[0, 1], [1, 2], [0, 2]][: state["line_limits"]["unlocked"]]
        for pair in pairs:
            action = {"type": "create_path", "stations": pair, "loop": False}
            self.assertTrue(env.step(action, dt_ms=0)[3]["action_ok"])
        full = enumerate_edits(env.observe()["structured"])
        self.assertNotIn("create", {edit.kind for edit in full})

    def test_every_listed_route_and_fleet_edit_is_accepted(self):
        env = _env()
        env.step({"type": "create_path", "stations": [0, 1], "loop": False}, dt_ms=0)
        state = env.observe()["structured"]
        edits = [e for e in enumerate_edits(state) if e.kind != "create"]
        self.assertIn(Edit("assign_locomotive", line=0), edits)
        self.assertNotIn(Edit("unassign_locomotive", line=0), edits)
        for edit in edits:
            trial = _env()
            trial.step(
                {"type": "create_path", "stations": [0, 1], "loop": False}, dt_ms=0
            )
            with self.subTest(edit=edit.to_dict()):
                info = trial.step(edit_action(edit, state), dt_ms=0)[3]
                self.assertTrue(info["action_ok"], info.get("rejection"))

    def test_two_station_loops_are_listed_and_accepted(self):
        env = _env()
        env.step({"type": "create_path", "stations": [0, 1], "loop": False}, dt_ms=0)
        state = env.observe()["structured"]
        self.assertIn(Edit("close_loop", line=0), enumerate_edits(state))
        action = edit_action(Edit("close_loop", line=0), state)
        self.assertTrue(env.step(action, dt_ms=0)[3]["action_ok"])
        env.step(
            {
                "type": "replace_path",
                "path_index": 0,
                "stations": [0, 1, 2],
                "loop": True,
            },
            dt_ms=0,
        )
        state = env.observe()["structured"]
        drop = Edit("drop", line=0, position=2)
        self.assertIn(drop, enumerate_edits(state))
        self.assertTrue(env.step(edit_action(drop, state), dt_ms=0)[3]["action_ok"])

    def test_decomposes_a_multi_station_create(self):
        env = _env()
        before = env.observe()["structured"]
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True}, dt_ms=0)
        after = env.observe()["structured"]
        self.assertEqual(
            decompose_action(
                {"type": "create_path", "stations": [0, 1, 2], "loop": True},
                before,
                after,
            ),
            [
                Edit("create", station=0, other=1),
                Edit("extend", line=0, station=2, end="tail"),
                Edit("close_loop", line=0),
            ],
        )

    def test_rejects_actions_without_an_edit_form(self):
        state = _env().observe()["structured"]
        with self.assertRaisesRegex(EditConversionError, "'pause' has no edit form"):
            decompose_action({"type": "pause"}, state, state)


class TestLineLimitsObservation(unittest.TestCase):
    def test_preset_observation_reports_line_slots(self):
        state = _env().observe()["structured"]
        self.assertEqual(
            state["line_limits"],
            {"unlocked": 3, "max": 7, "locomotives_per_line": 4},
        )

    def test_default_observation_is_unchanged(self):
        env = MiniMetroEnv()
        env.reset(seed=1)
        self.assertNotIn("line_limits", env.observe()["structured"])


if __name__ == "__main__":
    unittest.main()
