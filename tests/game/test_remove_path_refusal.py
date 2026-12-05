import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from env import MiniMetroEnv
from geometry.point import Point


class TestRemovePathReportsRefusal(unittest.TestCase):
    """remove_path used to report success even when the game kept the line."""

    def setUp(self) -> None:
        self.env = MiniMetroEnv()
        self.env.reset(seed=3)
        _, _, _, info = self.env.step(
            {"type": "create_path", "stations": [0, 1, 2], "loop": True}
        )
        self.assertTrue(info["action_ok"])
        self.env.step({"type": "assign_locomotive", "path_index": 0})
        self.path = self.env.mediator.paths[0]

    def _assert_refused_and_kept(self, action: dict) -> dict:
        _, _, _, info = self.env.step(action)
        self.assertFalse(info["action_ok"], "a refused removal must not report success")
        self.assertIn(self.path, self.env.mediator.paths)
        self.assertIsInstance(info.get("rejection"), str)
        return info

    def test_line_being_edited_is_refused_by_index_and_by_id(self) -> None:
        self.path.temp_point = Point(10, 10)  # a mouse redraw is in progress
        info = self._assert_refused_and_kept({"type": "remove_path", "path_index": 0})
        self.assertIn("being edited", info["rejection"])
        self._assert_refused_and_kept({"type": "remove_path", "path_id": self.path.id})

    def test_mid_change_fleet_state_is_refused(self) -> None:
        # A train that no longer agrees with its line about ownership.
        self.path.metros[0].path_id = "Path-elsewhere"
        info = self._assert_refused_and_kept({"type": "remove_path", "path_index": 0})
        self.assertIn("mid-change", info["rejection"])

    def test_removal_rolled_back_after_a_failure_is_refused(self) -> None:
        mediator = self.env.mediator

        def fail(path):
            raise RuntimeError("simulated failure during removal")

        mediator.release_color_for_path = fail
        self._assert_refused_and_kept({"type": "remove_path", "path_index": 0})
        self.assertEqual(len(mediator.metros), 1, "the rollback restores the train")

    def test_line_with_a_repeated_station_explains_how_to_recover(self) -> None:
        # Codex review: a line through [0, 1, 2, 1] is treated as incomplete, so it
        # can't be removed or take a locomotive. create_path now refuses that route;
        # a hand drag can still draw it, so build it the way a drag does.
        env = MiniMetroEnv()
        env.reset(seed=3)
        create = {"type": "create_path", "stations": [0, 1, 2, 1]}
        self.assertIn("repeats a station", env.step(create)[3]["rejection"])
        mediator = env.mediator
        mediator.start_path_on_station(mediator.stations[0])
        for index in (1, 2):
            mediator.add_station_to_path(mediator.stations[index])
        mediator.end_path_on_station(mediator.stations[1])
        self.assertEqual(len(mediator.paths), 1)
        for action in (
            {"type": "remove_path", "path_index": 0},
            {"type": "assign_locomotive", "path_index": 0},
        ):
            _, _, _, info = env.step(action)
            self.assertFalse(info["action_ok"], action)
            self.assertIn("visits S1 more than once", info["rejection"])
            self.assertIn("replace_path", info["rejection"])
            self.assertNotIn("being edited", info["rejection"])
        redraw = {"type": "replace_path", "path_index": 0, "stations": [0, 1, 2]}
        self.assertTrue(env.step(redraw)[3]["action_ok"])
        self.assertTrue(
            env.step({"type": "remove_path", "path_index": 0})[3]["action_ok"]
        )

    def test_successful_removal_still_reports_success(self) -> None:
        _, _, _, info = self.env.step({"type": "remove_path", "path_index": 0})
        self.assertTrue(info["action_ok"])
        self.assertEqual(self.env.mediator.paths, [])


if __name__ == "__main__":
    unittest.main()
