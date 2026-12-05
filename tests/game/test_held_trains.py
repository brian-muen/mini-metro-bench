"""Removing a line lets its running trains finish their run (mm-current-7).

The line's slot returns at once. Each running train keeps its riders, boards
no one, stops at its next station and lets
everyone off there, and only then returns its locomotive and carriages.
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from env import MiniMetroEnv


class HeldTrainsTest(unittest.TestCase):
    def make(self, preset):
        env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
        env.reset(seed=0)
        for action in (
            {"type": "create_path", "stations": [0, 1, 2], "loop": False},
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

    def remove_while_riding(self, env):
        mediator = env.mediator
        metro = mediator.paths[0].metros[0]
        self.run_until(env, lambda: metro.passengers and metro.current_station is None)
        riders = list(metro.passengers)
        free = mediator.available_locomotives
        self.assertTrue(
            env.step({"type": "remove_path", "path_index": 0})[3]["action_ok"]
        )
        return mediator, metro, riders, free

    def test_a_removed_lines_train_drives_on_and_unloads_at_its_next_station(self):
        env = self.make("mm-current-7")
        mediator, metro, riders, free = self.remove_while_riding(env)
        self.assertEqual(mediator.paths, [])
        self.assertEqual(metro.passengers, riders)  # still aboard
        self.assertEqual(mediator.available_locomotives, free)  # not back yet
        self.run_until(env, lambda: mediator.available_locomotives == free + 1)
        self.assertEqual(metro.passengers, [])
        stop = metro.current_station
        self.assertIsNotNone(stop)
        for rider in riders:
            delivered = rider not in mediator.passengers
            self.assertTrue(delivered or rider in stop.passengers, rider)

    def test_a_save_leaves_held_riders_out_while_digest_tracks_them(self):
        # A held train is not saved, so neither are its riders. Before, the save check
        # found them in no holder and every recorded game removing a line with riders
        # aboard a running train crashed ("is not located in any holder").
        from save_game import serialize_game
        from state_digest import state_digest

        for preset in ("mm-current-7", "mm-current-12"):
            env = self.make(preset)
            mediator, metro, riders, _ = self.remove_while_riding(env)
            before = state_digest(mediator)
            riders[0].wait_ms += 1
            self.assertNotEqual(before, state_digest(mediator))
            riders[0].wait_ms -= 1
            saved = {record["id"] for record in serialize_game(mediator)["passengers"]}
            self.assertTrue(saved.isdisjoint(rider.id for rider in riders), preset)
            self.run_until(env, lambda: not metro.passengers)
            saved = {record["id"] for record in serialize_game(mediator)["passengers"]}
            waiting = [r for r in riders if r in mediator.passengers]
            self.assertTrue(saved.issuperset(r.id for r in waiting), preset)

    def test_a_recorded_game_removing_a_line_mid_ride_replays(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
        from harness.records.recorder import RecordingEnv
        from harness.records.replay import verify_record

        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16))
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
        env.step({"type": "assign_locomotive", "path_index": 0})
        metro = env.env.mediator.paths[0].metros[0]
        for _ in range(20000):
            if metro.passengers and metro.current_station is None:
                break
            env.step({"type": "noop"}, dt_ms=16)
        self.assertTrue(metro.passengers)
        env.step({"type": "remove_path", "path_index": 0})
        for _ in range(600):
            env.step({"type": "noop"}, dt_ms=16)
        result = verify_record(env.record())
        self.assertTrue(result.ok, result.describe())

    def test_older_presets_drop_the_riders_at_once(self):
        env = self.make("mm-current-6")
        mediator, metro, riders, free = self.remove_while_riding(env)
        self.assertEqual(metro.passengers, [])
        self.assertEqual(mediator.available_locomotives, free + 1)

    def test_a_held_train_boards_no_one(self):
        env = self.make("mm-current-7")
        mediator, metro, riders, _ = self.remove_while_riding(env)
        self.run_until(env, lambda: metro.current_station is not None)
        env.step()
        self.assertEqual(metro.passengers, [])


if __name__ == "__main__":
    unittest.main()
