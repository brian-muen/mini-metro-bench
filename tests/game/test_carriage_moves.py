"""Dragging a carriage from one train to another (mm-current-7).

The rearmost carriage is taken, its train is forced to stop at its next station
where the riders who no longer fit get off, and only then does the carriage join
the target train.
"""

import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import carriage_moves
from env import MiniMetroEnv


def move(source, train, target, to_train):
    return {
        "type": "move_carriage",
        "path_index": source,
        "train_index": train,
        "to_path_index": target,
        "to_train_index": to_train,
    }


class CarriageMoveTest(unittest.TestCase):
    def make(self, preset="mm-current-7"):
        env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
        env.reset(seed=0)
        env.mediator.num_carriages += 1  # London starts with none; as a weekly win
        for action in (
            {"type": "create_path", "stations": [0, 1], "loop": False},
            {"type": "create_path", "stations": [1, 2], "loop": False},
            {"type": "assign_locomotive", "path_index": 0},
            {"type": "assign_locomotive", "path_index": 1},
            {"type": "attach_carriage", "path_index": 0},
        ):
            self.assertTrue(env.step(action)[3]["action_ok"], action)
        return env

    def run_until(self, env, condition, limit=20000):
        for _ in range(limit):
            if condition():
                return
            env.step()
        self.fail("condition never held")

    def test_the_carriage_joins_the_target_after_the_source_train_stops(self):
        env = self.make()
        mediator = env.mediator
        source = mediator.paths[0].metros[0]
        target = mediator.paths[1].metros[0]
        self.run_until(env, lambda: source.current_station is None)
        carriage = source.carriages[-1]
        spare = mediator.available_carriages
        info = env.step(move(0, 0, 1, 0))[3]
        self.assertTrue(info["action_ok"], info.get("rejection"))
        if source.current_station is None:
            self.assertIn(carriage, source.carriages)  # not until the next stop
            self.assertNotIn(carriage, target.carriages)
        self.run_until(env, lambda: carriage in target.carriages)
        self.assertNotIn(carriage, source.carriages)
        self.assertLessEqual(len(source.passengers), source.capacity)
        self.assertEqual(mediator.available_carriages, spare)

    def test_riders_who_no_longer_fit_get_off_at_that_station(self):
        def shape(kind):
            return SimpleNamespace(type=kind)

        station = SimpleNamespace(shape=shape("circle"), passengers=[])
        carriage = SimpleNamespace(capacity=6)
        riders = [SimpleNamespace(destination_shape=shape("rect")) for _ in range(9)]
        riders[-1].destination_shape = shape("circle")  # last aboard, home here
        source = SimpleNamespace(
            carriages=[carriage],
            passengers=list(riders),
            current_station=station,
            capacity=12,
        )
        target = SimpleNamespace(carriages=[], current_station=None)
        source.carriage_move = (carriage, target)
        host = SimpleNamespace(
            paths=[SimpleNamespace(metros=[source, target])],
            travel_plans={},
            passengers=list(riders),
        )
        carriage_moves.settle(host)
        self.assertEqual((source.carriages, target.carriages), ([], [carriage]))
        self.assertEqual(source.passengers, riders[:6])
        self.assertEqual(station.passengers, riders[6:8])
        self.assertNotIn(riders[8], host.passengers)  # delivered

    def test_bad_moves_say_what_would_work(self):
        env = self.make()
        info = env.step(move(1, 0, 0, 0))[3]
        self.assertFalse(info["action_ok"])
        self.assertIn("has no carriage", info["rejection"])
        info = env.step(move(0, 0, 0, 0))[3]
        self.assertIn("another train", info["rejection"])
        info = env.step(move(0, 0, 1, 4))[3]
        self.assertIn("not a train of L1, which has 1", info["rejection"])

    def test_older_presets_reject_the_move(self):
        env = self.make("mm-current-6")
        info = env.step(move(0, 0, 1, 0))[3]
        self.assertFalse(info["action_ok"])
        self.assertIn("not part of rules preset 'mm-current-6'", info["rejection"])


if __name__ == "__main__":
    unittest.main()
