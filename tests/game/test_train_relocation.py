"""Experience contract for dragging a running train to any line (mm-current-7)."""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from config import station_size
from env import MiniMetroEnv
from geometry.utils import distance
from train_relocation import DROP_SETBACK


def move(source, train, target, station, direction=None):
    action = {
        "type": "move_locomotive",
        "path_index": source,
        "train_index": train,
        "to_path_index": target,
        "to_station_index": station,
    }
    if direction is not None:
        action["direction"] = direction
    return action


class TrainRelocationTest(unittest.TestCase):
    def make_env(self, preset="mm-current-7"):
        env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
        env.reset(seed=0)
        for action in (
            {"type": "create_path", "stations": [0, 1], "loop": False},
            {"type": "create_path", "stations": [1, 2], "loop": False},
            {"type": "assign_locomotive", "path_index": 0},
        ):
            self.assertTrue(env.step(action)[3]["action_ok"], action)
        return env

    def run_until(self, env, condition, limit=20000):
        for _ in range(limit):
            if condition():
                return
            env.step()
        self.fail("condition never held")

    def test_a_running_train_moves_to_another_line_after_its_next_stop(self):
        env = self.make_env()
        mediator = env.mediator
        source, target = mediator.paths
        metro = source.metros[0]
        carriages = len(metro.carriages)
        self.run_until(env, lambda: metro.passengers and metro.current_station is None)
        info = env.step(move(0, 0, 1, 2))[3]
        self.assertTrue(info["action_ok"], info.get("rejection"))
        self.run_until(env, lambda: metro in target.metros)
        self.assertEqual((source.metros, metro.passengers), ([], []))
        self.assertEqual((metro.path_id, len(metro.carriages)), (target.id, carriages))
        self.assertEqual(len(mediator.metros), 1)
        # S2 ends L1: the train appears just short of it, from rest, heading in.
        self.assertIs(metro.current_segment.end_station, mediator.stations[2])
        self.assertTrue(metro.is_forward)
        self.assertEqual((metro.current_station, metro.speed), (None, 0.0))

    def test_a_train_can_move_along_its_own_line(self):
        env = self.make_env()
        source = env.mediator.paths[0]
        metro = source.metros[0]
        env.step()
        self.assertTrue(env.step(move(0, 0, 0, 1))[3]["action_ok"])
        self.run_until(env, lambda: getattr(metro, "relocation", None) is None)
        self.assertEqual(source.metros, [metro])
        self.assertIs(metro.current_segment.end_station, env.mediator.stations[1])

    def test_a_dropped_train_stops_and_boards_the_crowd_at_its_drop_station(self):
        env = self.make_env()
        mediator = env.mediator
        metro = mediator.paths[0].metros[0]
        s2 = mediator.stations[2]
        self.run_until(
            env, lambda: len(s2.passengers) >= 3 and metro.current_station is None
        )
        waiting = len(s2.passengers)
        self.assertTrue(env.step(move(0, 0, 1, 2))[3]["action_ok"])
        self.run_until(env, lambda: metro in mediator.paths[1].metros)
        self.assertIsNone(metro.current_station)
        gap = distance(metro.position, s2.position)
        self.assertTrue(DROP_SETBACK / 2 < gap <= DROP_SETBACK + station_size, gap)
        self.run_until(env, lambda: metro.current_station is s2, limit=300)
        self.run_until(env, lambda: len(s2.passengers) < waiting, limit=200)
        self.assertTrue(metro.passengers)

    def test_the_drop_can_choose_the_trains_direction(self):
        env = MiniMetroEnv(rules_preset="mm-current-7", dt_ms=16)
        env.reset(seed=0)
        for action in (
            {"type": "create_path", "stations": [0, 1, 2], "loop": False},
            {"type": "assign_locomotive", "path_index": 0},
        ):
            self.assertTrue(env.step(action)[3]["action_ok"], action)
        mediator = env.mediator
        metro = mediator.paths[0].metros[0]
        env.step()
        s1 = mediator.stations[1]

        def heading():
            segment = metro.current_segment
            return segment.end_station if metro.is_forward else segment.start_station

        for direction, forward, after in (("backward", False, 0), ("forward", True, 2)):
            self.run_until(env, lambda: metro.current_station is None)
            info = env.step(move(0, 0, 0, 1, direction))[3]
            self.assertTrue(info["action_ok"], info.get("rejection"))
            self.run_until(env, lambda: getattr(metro, "relocation", None) is None)
            # It approaches S1 already travelling the chosen way, then carries on.
            self.assertEqual((heading(), metro.is_forward), (s1, forward))
            self.run_until(
                env, lambda: heading() is not None and heading() is not s1, limit=600
            )
            self.assertIs(heading(), mediator.stations[after])

    def test_a_direction_off_the_end_of_a_line_is_rejected(self):
        env = self.make_env()
        env.step()
        info = env.step(move(0, 0, 1, 2, "forward"))[3]
        self.assertFalse(info["action_ok"])
        self.assertIn("S2 ends L1", info["rejection"])
        info = env.step(move(0, 0, 1, 2, "sideways"))[3]
        self.assertIn("'forward' or 'backward'", info["rejection"])

    def test_a_train_stopped_at_a_station_cannot_be_picked_up(self):
        env = self.make_env()
        metro = env.mediator.paths[0].metros[0]
        self.run_until(env, lambda: metro.current_station is not None)
        info = env.step(move(0, 0, 1, 2))[3]
        self.assertFalse(info["action_ok"])
        self.assertIn("stopped at a station", info["rejection"])

    def test_older_presets_keep_the_two_step_return_and_assign(self):
        env = self.make_env("mm-current-6")
        info = env.step(move(0, 0, 1, 2))[3]
        self.assertFalse(info["action_ok"])
        self.assertIn("not part of rules preset 'mm-current-6'", info["rejection"])

    def test_bad_targets_name_what_would_work(self):
        env = self.make_env()
        env.step()
        info = env.step(move(0, 0, 1, 0))[3]
        self.assertIn("station S0 is not on L1", info["rejection"])
        info = env.step(move(0, 3, 1, 2))[3]
        self.assertIn("not a train of L0, which has 1", info["rejection"])


if __name__ == "__main__":
    unittest.main()
