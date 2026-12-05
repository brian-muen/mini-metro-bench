"""Agent state summaries name the active loss rule and authoritative game status."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from entity.passenger import Passenger
from env import MiniMetroEnv
from harness.prompt import describe_state
from harness.tools import GameTools
from rules_presets import RULES_PRESETS


def add_old_passenger(env):
    passenger = Passenger(env.mediator.stations[1].shape)
    passenger.wait_ms = 45_200
    env.mediator.stations[0].add_passenger(passenger)


class TestVlmStateStatus(unittest.TestCase):
    def test_every_overcrowding_preset_omits_wait_times_for_a_playable_board(self):
        for preset in RULES_PRESETS:
            with self.subTest(preset=preset):
                env = MiniMetroEnv(rules_preset=preset)
                env.reset(seed=9)
                add_old_passenger(env)
                text = describe_state(env.mediator, env.observe())
                self.assertFalse(env.mediator.is_game_over)
                self.assertIn("GAME RUNNING", text)
                self.assertIn("game_over=false", text)
                self.assertNotIn("longest wait", text)
                self.assertNotIn("45.2", text)
                self.assertNotIn("OVERDUE", text)
                stations = text.split("Stations:\n")[1].split("\n\nLines:")[0]
                for line in stations.splitlines():
                    self.assertIn("overcrowding timer 0.0 of", line)
                    self.assertIn("waiting:", line)

    def test_nonzero_timer_and_actual_game_over_are_distinct(self):
        env = MiniMetroEnv(rules_preset="mm-current-6")
        env.reset(seed=16)
        env.mediator.stations[0].overcrowding_ms = 4_000
        text = describe_state(env.mediator, env.observe())
        self.assertIn("GAME RUNNING", text)
        self.assertIn("overcrowding timer 4.0 of 45 s", text)
        env.mediator.is_game_over = True
        text = describe_state(env.mediator, env.observe())
        self.assertIn("GAME OVER", text)
        self.assertIn("game_over=true", text)
        self.assertNotIn("GAME RUNNING", text)

    def test_legacy_overdue_rule_keeps_wait_time_and_overdue_counts(self):
        env = MiniMetroEnv()
        env.reset(seed=9)
        env.mediator.game_over_rule = "overdue_passengers"
        add_old_passenger(env)
        env.mediator.stations[0].passengers[
            -1
        ].wait_ms = env.mediator.passenger_max_wait_time_ms
        text = describe_state(env.mediator, env.observe())
        self.assertIn("longest wait", text)
        self.assertIn("OVERDUE x1", text)
        self.assertIn("Overdue passengers now: 1", text)
        self.assertNotIn("overcrowding timer", text)

    def test_native_tools_use_the_same_rule_specific_dump(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=9, rules_preset="mm-current-6")
            try:
                text = game.call("observe", {})["content"][0]["text"]
                self.assertIn("GAME RUNNING", text)
                self.assertIn("game_over=false", text)
                self.assertNotIn("longest wait", text)
                self.assertIn("overcrowding timer 0.0 of 45 s", text)
            finally:
                game.close()
