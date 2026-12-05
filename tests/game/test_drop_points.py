"""mm-current-9: trains and carriages dropped on a point of a line (drop_points.py).

Any train can be picked up. A dropped train appears at the drop point heading
to the nearer end of the hop, a dropped carriage joins the nearest
train along the line, and nothing goes back to the toolbar.
"""

import os
import sys
import unittest
from dataclasses import replace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from action_rejection import explain_rejection
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from harness.records.replay import verify_record
from rules_presets import resolve_rules_preset

PRESET = "mm-current-9"


def _env(preset=PRESET):
    env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
    env.reset(seed=0)
    env.mediator.tunnel_bonus = 10
    return env


def _ok(env, action):
    info = env.step(action)[3]
    return info["action_ok"], info.get("rejection", "")


def _line(env, stations=(0, 1, 2)):
    ok, why = _ok(
        env, {"type": "create_path", "stations": list(stations), "loop": False}
    )
    assert ok, why
    return env.mediator.paths[-1]


def _stopped_train(env, path):
    """Run until the line's first train is stopped at a station."""

    metro = path.metros[0]
    for _ in range(3000):
        env.step()
        if metro.current_station is not None and metro.speed == 0:
            return metro
    raise AssertionError("the train never stopped at a station")


class PresetTest(unittest.TestCase):
    def test_it_is_mm_current_8_with_drop_points(self):
        eight = resolve_rules_preset("mm-current-8")
        nine = resolve_rules_preset(PRESET)
        self.assertEqual(
            nine.ruleset, replace(eight.ruleset, name=PRESET, drop_points=True)
        )
        self.assertEqual(nine.line_geometry, "original")


class TrainDropTest(unittest.TestCase):
    def setUp(self):
        self.env = _env()
        self.path = _line(self.env)
        self.assertTrue(
            _ok(self.env, {"type": "assign_locomotive", "path_index": 0})[0]
        )

    def move(self, hop, at, line=0):
        return _ok(
            self.env,
            {
                "type": "move_locomotive",
                "path_index": 0,
                "train_index": 0,
                "to_path_index": line,
                "to_hop_index": hop,
                "at": at,
            },
        )

    def test_a_train_stopped_at_a_station_can_be_picked_up(self):
        _line(self.env, (2, 0))
        _stopped_train(self.env, self.path)
        ok, why = self.move(0, 0.75, line=1)
        self.assertTrue(ok, why)

    def test_mm_current_8_still_refuses_a_stopped_train(self):
        env = _env("mm-current-8")
        path = _line(env)
        self.assertTrue(_ok(env, {"type": "assign_locomotive", "path_index": 0})[0])
        _stopped_train(env, path)
        ok, why = _ok(
            env,
            {
                "type": "move_locomotive",
                "path_index": 0,
                "train_index": 0,
                "to_path_index": 0,
                "to_station_index": 1,
            },
        )
        self.assertFalse(ok)
        self.assertIn("stopped at a station", why)

    def test_the_train_appears_at_the_drop_heading_to_the_nearer_end(self):
        for at, forward in ((0.25, False), (0.75, True)):
            with self.subTest(at=at):
                self.setUp()
                other = _line(self.env, (2, 0))
                metro = _stopped_train(self.env, self.path)
                ok, why = self.move(0, at, line=1)
                self.assertTrue(ok, why)
                self.env.step()  # stopped at a station: it unloads and moves at once
                segment = other.path_segments[0]
                self.assertIs(metro.current_segment, segment)
                self.assertEqual(metro.is_forward, forward)
                expected = segment.point_at_progress(at).to_tuple()
                self.assertAlmostEqual(metro.position.left, expected[0], delta=5)
                self.assertAlmostEqual(metro.position.top, expected[1], delta=5)
                self.assertFalse(metro.passengers)

    def test_a_drop_ahead_on_its_own_hop_changes_nothing(self):
        metro = self.path.metros[0]
        for _ in range(3000):
            self.env.step()
            if metro.current_station is None and metro.current_segment in (
                self.path.path_segments
            ):
                break
        hop = self.path.path_segments.index(metro.current_segment)
        ok, why = self.move(hop, 0.9 if metro.is_forward else 0.1)
        self.assertFalse(ok)
        self.assertIn("changes nothing", why)

    def test_a_drop_on_the_next_hop_from_a_station_changes_nothing(self):
        metro = self.path.metros[0]
        for _ in range(3000):
            self.env.step()
            index = self.path.segments.index(metro.current_segment)
            if index % 2 == 1:  # the padding at a middle station
                break
        else:
            self.fail("the train never reached the middle station")
        ahead = index // 2 + 1 if metro.is_forward else index // 2
        ok, why = self.move(ahead, 0.9 if metro.is_forward else 0.1)
        self.assertFalse(ok)
        self.assertIn("changes nothing", why)

    def test_removing_the_source_line_still_delivers_the_train_to_its_drop(self):
        other = _line(self.env, (2, 0))
        metro = self.path.metros[0]
        for _ in range(3000):
            self.env.step()
            if metro.current_station is None and metro.speed > 0:
                break
        ok, why = _ok(
            self.env,
            {
                "type": "move_locomotive",
                "path_index": 0,
                "train_index": 0,
                "to_path_index": 1,
                "to_hop_index": 0,
                "at": 0.5,
            },
        )
        self.assertTrue(ok, why)
        self.assertTrue(_ok(self.env, {"type": "remove_path", "path_index": 0})[0])
        for _ in range(3000):
            self.env.step()
            if metro in other.metros:
                break
        self.assertIn(metro, other.metros)
        self.assertIn(metro, self.env.mediator.metros)


class ToolbarAndCarriageTest(unittest.TestCase):
    def setUp(self):
        self.env = _env()
        self.path = _line(self.env)
        self.env.mediator.num_carriages = 3

    def test_nothing_goes_back_to_the_toolbar(self):
        self.assertTrue(
            _ok(self.env, {"type": "assign_locomotive", "path_index": 0})[0]
        )
        self.assertTrue(_ok(self.env, {"type": "attach_carriage", "path_index": 0})[0])
        for kind in ("unassign_locomotive", "cancel_unassignment", "detach_carriage"):
            with self.subTest(kind):
                ok, why = _ok(self.env, {"type": kind, "path_index": 0})
                self.assertFalse(ok)
                self.assertIn("toolbar", why)

    def test_a_new_train_starts_at_its_drop_point(self):
        ok, why = _ok(
            self.env,
            {
                "type": "assign_locomotive",
                "path_index": 0,
                "to_hop_index": 1,
                "at": 0.3,
            },
        )
        self.assertTrue(ok, why)
        metro = self.path.metros[-1]
        self.assertIs(metro.current_segment, self.path.path_segments[1])
        self.assertFalse(metro.is_forward)

    def test_a_dropped_carriage_joins_the_nearest_train(self):
        for hop, at in ((0, 0.1), (1, 0.9)):
            ok, why = _ok(
                self.env,
                {
                    "type": "assign_locomotive",
                    "path_index": 0,
                    "to_hop_index": hop,
                    "at": at,
                },
            )
            self.assertTrue(ok, why)
        near_start, near_end = self.path.metros
        ok, why = _ok(
            self.env,
            {"type": "attach_carriage", "path_index": 0, "to_hop_index": 1, "at": 0.8},
        )
        self.assertTrue(ok, why)
        self.assertEqual((len(near_start.carriages), len(near_end.carriages)), (0, 1))

    def test_a_moved_carriage_goes_to_the_train_nearest_the_drop(self):
        for hop, at in ((0, 0.1), (1, 0.9)):
            _ok(
                self.env,
                {
                    "type": "assign_locomotive",
                    "path_index": 0,
                    "to_hop_index": hop,
                    "at": at,
                },
            )
        near_start, near_end = self.path.metros
        _ok(
            self.env,
            {"type": "attach_carriage", "path_index": 0, "to_hop_index": 0, "at": 0.0},
        )
        self.assertEqual(len(near_start.carriages), 1)
        ok, why = _ok(
            self.env,
            {
                "type": "move_carriage",
                "path_index": 0,
                "train_index": 0,
                "to_path_index": 0,
                "to_hop_index": 1,
                "at": 1.0,
            },
        )
        self.assertTrue(ok, why)
        self.assertIs(near_start.carriage_move[1], near_end)

    def test_a_malformed_drop_names_the_input(self):
        why = explain_rejection(
            self.env.mediator,
            {
                "type": "assign_locomotive",
                "path_index": 0,
                "to_hop_index": 9,
                "at": 0.5,
            },
        )
        self.assertIn("to_hop_index 9", why)


class ReplayTest(unittest.TestCase):
    def test_a_recorded_game_with_drops_replays(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset=PRESET))
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
        env.step(
            {"type": "assign_locomotive", "path_index": 0, "to_hop_index": 1, "at": 0.4}
        )
        for _ in range(200):
            env.step()
        env.step(
            {
                "type": "move_locomotive",
                "path_index": 0,
                "train_index": 0,
                "to_path_index": 0,
                "to_hop_index": 0,
                "at": 0.6,
            }
        )
        for _ in range(400):
            env.step()
        result = verify_record(env.record())
        self.assertTrue(result.ok, result.describe())


class BriefingTest(unittest.TestCase):
    def test_the_vlm_briefing_teaches_drop_points_and_no_returns(self):
        from harness.prompt import system_prompt

        nine, eight = system_prompt(PRESET), system_prompt("mm-current-8")
        for text in ('"to_hop_index": 3, "at": 0.7', "even one stopped at a station"):
            self.assertIn(text, nine)
            self.assertNotIn(text, eight)
        self.assertIn("Nothing goes back to the toolbar", nine)
        self.assertNotIn('"to_station_index"', nine)
        self.assertNotIn('"to_train_index"', nine)
        self.assertIn('"to_station_index"', eight)


if __name__ == "__main__":
    unittest.main()
