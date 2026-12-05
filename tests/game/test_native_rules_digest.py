"""Replay must distinguish every future-affecting state added by mm7--mm12."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from env import MiniMetroEnv
from state_digest import state_digest


class NativeRulesDigestTest(unittest.TestCase):
    def game(self):
        env = MiniMetroEnv(rules_preset="mm-current-12")
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1]}, dt_ms=0)
        env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
        return env

    def test_grace_active_and_checked_hour_are_distinguished(self):
        for field, value in [
            ("overcrowding_grace_ms", 5000),
            ("overcrowding_active", True),
        ]:
            with self.subTest(field=field):
                host = self.game().mediator
                before = state_digest(host)
                setattr(host.stations[0], field, value)
                self.assertNotEqual(before, state_digest(host))
        host = self.game().mediator
        before = state_digest(host)
        host.overcrowding_checked_hour = 9
        self.assertNotEqual(before, state_digest(host))

    def test_persistent_corner_and_pending_moves_are_distinguished(self):
        host = self.game().mediator
        path, metro = host.paths[0], host.metros[0]
        before = state_digest(host)
        key = next(iter(path.hop_corners))
        path.hop_corners[key] = (123.0, 456.0)
        self.assertNotEqual(before, state_digest(host))
        before = state_digest(host)
        from drop_points import Drop

        metro.relocation = (path, Drop(0, 0.25), None)
        self.assertNotEqual(before, state_digest(host))
        before = state_digest(host)
        metro.carriage_move = (SimpleNamespace(id="Carriage-example"), metro)
        self.assertNotEqual(before, state_digest(host))

    def test_held_geometry_and_motion_are_in_the_digest(self):
        env = self.game()
        for _ in range(250):
            env.step_noop(16)
            if env.mediator.metros[0].current_station is None:
                break
        self.assertTrue(
            env.step({"type": "remove_path", "path_index": 0}, dt_ms=0)[3]["action_ok"]
        )
        host = env.mediator
        self.assertTrue(host._held_trains)
        before = state_digest(host)
        path, metro = host._held_trains[0]
        metro.speed += 0.001
        self.assertNotEqual(before, state_digest(host))
        before = state_digest(host)
        path.segments[0].polyline[0].left += 1
        self.assertNotEqual(before, state_digest(host))

    def test_two_independent_runs_still_hash_equal(self):
        self.assertEqual(
            state_digest(self.game().mediator), state_digest(self.game().mediator)
        )
