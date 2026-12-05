import io
import json
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pygame

import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from rules_presets import CURRENT_RULES_PRESET, resolve_rules_preset

# Harness-mechanics tests below were written against a 20 s week (an offer within a
# few 5 s turns); mm-current-3's week is 140 s, so they name the preset they need.
TWENTY_SECOND_WEEK = "mm-current-2"
from harness.frame import render_frame
from harness.prompt import describe_state, parse_reply


def _reply(*actions: dict, plan: str = "") -> str:
    return json.dumps({"plan": plan, "actions": list(actions)})


class TestParseReply(unittest.TestCase):
    def test_accepts_fenced_json_and_keeps_plan(self) -> None:
        text = (
            'Thinking...\n```json\n{"plan": "loop", "actions": [{"type": "noop"}]}\n```'
        )
        decision = parse_reply(text)
        self.assertEqual(decision.actions, [{"type": "noop"}])
        self.assertEqual(decision.plan, "loop")
        self.assertEqual(decision.errors, [])

    def test_reports_reply_without_json(self) -> None:
        decision = parse_reply("I would connect the circle to the triangle.")
        self.assertEqual(decision.actions, [])
        self.assertEqual(len(decision.errors), 1)
        self.assertIn("no JSON object", decision.errors[0])

    def test_drops_malformed_actions_with_named_reason(self) -> None:
        text = _reply(
            {"type": "create_path", "stations": [0, 1], "loop": False},
            {"type": "teleport", "path_index": 0},
            {"type": "assign_locomotive", "path_index": -1},
        )
        decision = parse_reply(text)
        self.assertEqual(
            decision.actions,
            [{"type": "create_path", "stations": [0, 1], "loop": False}],
        )
        self.assertEqual(len(decision.errors), 2)
        self.assertIn("actions[1]", decision.errors[0])
        self.assertIn("teleport", decision.errors[0])
        self.assertIn("actions[2]", decision.errors[1])

    def test_caps_actions_per_turn(self) -> None:
        decision = parse_reply(_reply(*({"type": "noop"} for _ in range(20))))
        self.assertEqual(len(decision.actions), 8)
        self.assertEqual(decision.dropped, 12)
        self.assertIn("only the first 8", decision.errors[0])


class TestFrameAndState(unittest.TestCase):
    def test_frame_is_png_of_requested_size(self) -> None:
        from env import MiniMetroEnv

        env = MiniMetroEnv()
        env.reset(seed=3)
        png = render_frame(env.mediator, size=(640, 360))
        image = pygame.image.load(io.BytesIO(png), "frame.png")
        self.assertEqual(image.get_size(), (640, 360))

    def test_state_lists_station_indices_waits_and_resources(self) -> None:
        from env import MiniMetroEnv

        env = MiniMetroEnv()
        observation = env.reset(seed=3)
        for _ in range(50):
            observation, _, _, _ = env.step({"type": "noop"}, dt_ms=100)
        text = describe_state(env.mediator, observation)
        self.assertIn("S0", text)
        self.assertIn("S2", text)
        self.assertIn("waiting", text)
        self.assertIn("locomotives available: 4", text)
        self.assertIn("lines in use: 0 of 1", text)

    def test_rules_and_state_describe_station_overcrowding(self) -> None:
        from entity.passenger import Passenger
        from env import MiniMetroEnv
        from harness.prompt import SYSTEM_PROMPT

        self.assertIn("more than 6", SYSTEM_PROMPT)
        self.assertNotIn("overdue", SYSTEM_PROMPT)
        env = MiniMetroEnv()
        env.reset(seed=3)
        crowded = env.mediator.stations[0]
        for _ in range(7):
            crowded.add_passenger(Passenger(env.mediator.stations[1].shape))
        observation, _, _, _ = env.step({"type": "noop"}, dt_ms=4_000)

        text = describe_state(env.mediator, observation)

        limit_s = env.mediator.station_overcrowding_limit_ms / 1000
        self.assertIn(f"overcrowding timer 4.0 of {limit_s:.0f} s", text)
        self.assertIn(
            f"Worst overcrowding timer: 4.0 s (game ends at {limit_s:.0f} s)", text
        )
        self.assertNotIn("Overdue passengers", text)


class TestHarnessLoop(unittest.TestCase):
    def test_cadence_carries_across_short_turns(self) -> None:
        # Codex review: restarting the 17/17/16 pattern each turn and running a
        # shortened final step made short turns simulate extra 60 Hz steps.
        from harness.game import TurnClock, advance_turn, new_env

        split, continuous = new_env(3, None), new_env(3, None)
        clock = TurnClock()
        for _ in range(10):
            advance_turn(split, 10, clock)
        advance_turn(continuous, 100)
        self.assertEqual(split.mediator.steps, continuous.mediator.steps)
        self.assertEqual(split.mediator.steps, 6)
        self.assertEqual(split.mediator.time_ms, 100)


class TestWeeklyOffers(unittest.TestCase):
    def test_harness_env_runs_the_weekly_calendar(self) -> None:
        from harness.game import new_env

        env = new_env(3, None)
        self.assertTrue(env.weekly_offers)
        self.assertTrue(env.mediator.week_calendar)
        self.assertTrue(env.mediator.interchange_offers_enabled)

    def test_system_prompt_documents_the_weekly_actions(self) -> None:
        from harness.prompt import SYSTEM_PROMPT

        for fragment in ("choose_offer", "place_interchange", "18", "4x"):
            self.assertIn(fragment, SYSTEM_PROMPT)

    def test_parse_reply_accepts_and_validates_weekly_actions(self) -> None:
        decision = parse_reply(
            _reply(
                {"type": "choose_offer", "offer_index": 1},
                {"type": "place_interchange", "station_index": 2},
                {"type": "choose_offer", "offer_index": "0"},
                {"type": "place_interchange", "station": 2},
                {"type": "choose_offer", "offer_index": True},
            )
        )
        self.assertEqual(
            decision.actions,
            [
                {"type": "choose_offer", "offer_index": 1},
                {"type": "place_interchange", "station_index": 2},
            ],
        )
        self.assertEqual(decision.dropped, 3)
        self.assertIn(
            "'offer_index' must be a non-negative integer", decision.errors[0]
        )
        self.assertIn("takes exactly 'type' and 'station_index'", decision.errors[1])

    def test_state_text_shows_inventory_and_interchange_stations(self) -> None:
        from env import MiniMetroEnv

        env = MiniMetroEnv(weekly_offers=True)
        env.reset(seed=3)
        env.mediator.interchange_inventory = 1
        text = describe_state(env.mediator, env.observe())
        self.assertIn(
            "Interchanges in inventory: 1; place one with place_interchange", text
        )
        env.step({"type": "place_interchange", "station_index": 1})
        text = describe_state(env.mediator, env.observe())
        self.assertIn("S1 INTERCHANGE", text)
        self.assertIn("Interchange stations: S1", text)
        self.assertIn("Interchanges in inventory: 0", text)


class TestExpertRecord(unittest.TestCase):
    """The harness plays the canonical preset and writes a replayable v9 record."""

    def test_the_run_is_on_the_canonical_map_unless_one_is_named(self) -> None:
        from harness.game import new_env

        self.assertEqual(
            new_env(3, None).mediator.map_definition.map_definition_version,
            resolve_rules_preset(CURRENT_RULES_PRESET).map_definition_version,
        )
        self.assertEqual(
            new_env(
                3, "river", rules_preset="mm-current-5"
            ).mediator.map_definition.map_id,
            "river",
        )


if __name__ == "__main__":
    unittest.main()
