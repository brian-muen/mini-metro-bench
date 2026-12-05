"""Base passenger timings, versioned separately from old replays."""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from geometry.type import ShapeType
from harness.prompt import system_prompt
from harness.records.record import load_record
from harness.records.recorder import RecordingEnv
from harness.records.replay import verify_record
from rules_presets import CURRENT_RULES_PRESET, resolve_rules_preset
from tests.game.rules_preset_2_support import make_env

MM5 = "mm-current-5"
INTERVALS = {ShapeType.CIRCLE: 600, ShapeType.TRIANGLE: 1200, ShapeType.RECT: 800}


class TestPassengerBaseTimings(unittest.TestCase):
    def test_new_preset_pins_the_base_intervals(self):
        self.assertEqual(CURRENT_RULES_PRESET, "mm-current-6")
        previous = resolve_rules_preset("mm-current-4")
        preset = resolve_rules_preset(MM5)
        self.assertEqual(
            preset.ruleset,
            replace(
                previous.ruleset,
                name=MM5,
                passenger_spawn_intervals=(("2", 600), ("3", 1200), ("1", 800)),
            ),
        )
        self.assertEqual(preset.map_definition_version, 4)
        self.assertEqual(preset.config_pins, previous.config_pins)

    def test_every_common_station_has_its_shape_interval_across_seeds(self):
        for seed in (1, 7, 11):
            host = make_env(MM5, seed=seed).mediator
            for station in host.all_stations:
                if station.shape.type in INTERVALS:
                    self.assertEqual(
                        host.station_spawn_interval_steps[station],
                        INTERVALS[station.shape.type],
                    )
                else:
                    self.assertTrue(
                        630 <= host.station_spawn_interval_steps[station] <= 1170
                    )

    def test_actual_arrivals_obey_the_intervals_after_the_first_spawn(self):
        env = make_env(MM5)
        host = env.mediator
        for _ in range(1201):
            env.step()
        counts = {s.shape.type: len(s.passengers) for s in host.stations[:3]}
        self.assertEqual(
            counts, {ShapeType.CIRCLE: 3, ShapeType.TRIANGLE: 2, ShapeType.RECT: 2}
        )

    def test_speed_scales_counters_and_pause_freezes_them(self):
        env = make_env(MM5)
        host = env.mediator
        env.step()
        env.step({"type": "pause"})
        before = dict(host.station_steps_since_last_spawn)
        for _ in range(20):
            env.step()
        self.assertEqual(host.station_steps_since_last_spawn, before)
        env.step({"type": "resume"})
        host.game_speed_multiplier = 4
        for _ in range(300):
            env.step()
        self.assertEqual(
            {s.shape.type: len(s.passengers) for s in host.stations[:3]},
            {ShapeType.CIRCLE: 3, ShapeType.TRIANGLE: 2, ShapeType.RECT: 2},
        )

    def test_full_station_still_resets_its_attempt_counter(self):
        env = make_env(MM5)
        host = env.mediator
        env.step()
        station = next(s for s in host.stations if s.shape.type == ShapeType.CIRCLE)
        station.capacity = len(station.passengers)
        for _ in range(600):
            env.step()
        self.assertEqual(len(station.passengers), 1)
        self.assertEqual(host.station_steps_since_last_spawn[station], 0)
        station.capacity = 12
        env.step()
        self.assertEqual(len(station.passengers), 1)

    def test_older_presets_keep_randomized_legacy_intervals(self):
        for version in range(1, 5):
            host = make_env(f"mm-current-{version}").mediator
            self.assertEqual(host.ruleset.passenger_spawn_intervals, ())
            self.assertTrue(
                all(
                    630 <= n <= 1170 for n in host.station_spawn_interval_steps.values()
                )
            )

    def test_record_replays_through_multiple_arrivals(self):
        env = RecordingEnv(make_env(MM5))
        env.reset(seed=7)
        for _ in range(1201):
            env.step()
        result = verify_record(env.record())
        self.assertTrue(result.ok, result.describe())

    def test_briefing_explains_the_base_rate_and_its_limits(self):
        prompt = system_prompt(MM5)
        for text in ("10 s", "20 s", "13.33 s", "base", "scaling"):
            self.assertIn(text, prompt)
        self.assertNotIn("13.33 s", system_prompt("mm-current-4"))

    def test_invalid_interval_configuration_names_the_input_and_fix(self):
        rules = resolve_rules_preset(MM5).ruleset
        for intervals in (
            (("2", 0),),
            (("2", True),),
            (("bad", 600),),
            (("2", 600), ("2", 800)),
        ):
            with self.subTest(intervals=intervals):
                with self.assertRaisesRegex(
                    ValueError, "passenger_spawn_intervals.*positive.*unique"
                ):
                    replace(rules, passenger_spawn_intervals=intervals)


class TestFrozenFixture(unittest.TestCase):
    def test_published_fixture_replays_exactly(self):
        fixture = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "fixtures"
            / "expert-record-v9-mm-current-5.json"
        )
        record = load_record(fixture)
        self.assertEqual(record.rules_preset, MM5)
        result = verify_record(record)
        self.assertTrue(result.ok, result.describe())
        previous = replace(record, rules_preset="mm-current-4")
        self.assertFalse(verify_record(previous).ok)

    def test_generator_reproduces_the_fixture(self):
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        sys.path.insert(0, str(scripts))
        try:
            import make_expert_fixture_mm_current_5 as generator
        finally:
            sys.path.pop(0)
        self.assertEqual(generator.main(["--check"]), 0)
