"""The ``mm-current-4`` rules preset: mm-current-3 with a 128-station cap.

The map ``classic@4`` keeps stations at least 80 px apart so that many fit this
fixed screen.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import maps
from harness.records.record import load_record
from harness.records.replay import verify_record
from rules_presets import RULES_PRESETS, resolve_rules_preset
from save_game import serialize_game
from save_schema import validate_save
from tests.game.rules_preset_2_support import make_env

MM4 = "mm-current-4"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FIXTURE = SCRIPTS / "fixtures" / "expert-record-v9-mm-current-4.json"


def _gap(a, b) -> float:
    return math.dist(
        (a.position.left, a.position.top), (b.position.left, b.position.top)
    )


class TestPresetValues(unittest.TestCase):
    def test_it_is_mm_current_3_with_a_128_station_cap_on_classic_4(self):
        self.assertEqual(list(RULES_PRESETS)[3], MM4)
        preset = resolve_rules_preset(MM4)
        third = resolve_rules_preset("mm-current-3")
        self.assertEqual((preset.map_id, preset.map_definition_version), ("classic", 4))
        self.assertEqual(
            preset.ruleset, replace(third.ruleset, name=MM4, station_cap=128)
        )
        self.assertEqual(preset.config_pins, third.config_pins)
        classic = maps.resolve_map("classic", 4)
        self.assertEqual(
            classic,
            replace(
                maps.resolve_map("classic", 3),
                map_definition_version=4,
                min_station_separation=80,
            ),
        )
        self.assertEqual(maps.map_by_id("classic").map_definition_version, 2)

    def test_earlier_presets_keep_twenty_stations_without_a_minimum_gap(self):
        for name in ("mm-current-2", "mm-current-3"):
            env = make_env(name)
            self.assertEqual(env.mediator.num_stations, 20, name)
            self.assertIsNone(env.mediator.map_definition.min_station_separation)


class TestStations(unittest.TestCase):
    def test_128_stations_are_placed_at_least_80_px_apart(self):
        for seed in range(5):
            mediator = make_env(MM4, seed=seed).mediator
            stations = mediator.all_stations
            self.assertEqual(len(stations), 128)
            self.assertEqual(len(mediator.station_unlock_steps), 125)
            closest = min(_gap(a, b) for a, b in itertools.combinations(stations, 2))
            self.assertGreaterEqual(closest, 80, seed)

    def test_stations_keep_opening_past_twenty(self):
        env = make_env(MM4)
        mediator = env.mediator
        mediator.steps = mediator.station_unlock_steps[20] - 1
        env.step({"type": "noop"})
        self.assertEqual(mediator.unlocked_num_stations, 24)
        self.assertEqual(len(mediator.stations), 24)

    def test_a_128_station_game_still_digests(self):
        env = make_env(MM4)
        validate_save(serialize_game(env.mediator))


class TestFrozenFixture(unittest.TestCase):
    def test_the_committed_record_replays_exactly(self):
        record = load_record(FIXTURE)
        self.assertEqual(record.rules_preset, MM4)
        self.assertEqual((record.map_id, record.map_definition_version), ("classic", 4))
        kinds = [c.action["type"] for c in record.calls if c.action]
        self.assertIn("place_interchange", kinds)
        result = verify_record(record)
        self.assertTrue(result.ok, result.describe())

    def test_the_generator_reproduces_the_fixture_byte_for_byte(self):
        sys.path.insert(0, str(SCRIPTS))
        try:
            import make_expert_fixture_mm_current_4 as generator
        finally:
            sys.path.pop(0)
        self.assertEqual(generator.main(["--check"]), 0)

    def test_replaying_it_under_the_previous_preset_diverges(self):
        record = replace(
            load_record(FIXTURE), rules_preset="mm-current-3", map_definition_version=3
        )
        self.assertFalse(verify_record(record).ok)


class TestBriefing(unittest.TestCase):
    def test_the_briefing_states_the_128_station_cap(self):
        from harness.prompt import system_prompt

        prompt = system_prompt(MM4)
        self.assertIn("up to 128 stations", prompt)
        self.assertNotIn("20-station cap", prompt)
        self.assertIn("20-station cap", system_prompt("mm-current-3"))


class TestReviewRegressions(unittest.TestCase):
    def test_a_delivery_driven_map_keeps_twenty_stations_and_records(self):
        from env import MiniMetroEnv
        from harness.records.recorder import RecordingEnv

        env = RecordingEnv(MiniMetroEnv(rules_preset=MM4, map_definition=maps.RIVER))
        env.reset(seed=1)
        self.assertEqual(env.mediator.num_stations, 20)
        env.step({"type": "noop"})
        env.record()

    def test_a_cap_below_the_opening_stations_is_refused(self):
        from mediator import Mediator

        for cap in (1, 2):
            rules = replace(resolve_rules_preset(MM4).ruleset, station_cap=cap)
            with (
                self.subTest(cap),
                self.assertRaisesRegex(
                    ValueError, f"{cap} stations cannot open.*at least 3"
                ),
            ):
                Mediator(seed=1, map_definition=maps.CLASSIC_V4, ruleset=rules)

    def test_a_full_map_falls_back_to_the_roomiest_spot_and_terminates(self):
        import time

        from entity.get_entity import get_random_stations
        from simulation_context import SimulationContext

        def place():
            return [
                (s.position.left, s.position.top)
                for s in get_random_stations(
                    6, context=SimulationContext(1), min_separation=10_000
                )
            ]

        started = time.monotonic()
        first = place()
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(len(first), 6)
        self.assertEqual(first, place())

    def test_a_valid_candidate_wins_over_a_fallback(self):
        stations = make_env(MM4, seed=34).mediator.all_stations
        closest = min(_gap(a, b) for a, b in itertools.combinations(stations, 2))
        self.assertGreaterEqual(closest, 80)


if __name__ == "__main__":
    unittest.main()
