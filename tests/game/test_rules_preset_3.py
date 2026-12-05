"""The ``mm-current-3`` rules preset: London timing, spawning and weekly offers.

Days last 20 s and the overcrowding timer lasts 45 s. Station spawning and
weekly upgrade offers follow the London schedule and upgrade pool.
"""

from __future__ import annotations

import os
import random
import sys
import unittest
from collections import Counter

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import maps
from geometry.type import ShapeType
from offers import OfferKind, generate_offers
from overcrowding_settings import require_canonical_overcrowding
from rules_presets import RULES_PRESETS, resolve_rules_preset
from station_schedule import DAY_LENGTH_STEPS, SPECIAL, unlock_steps
from tests.game.rules_preset_2_support import make_env
from weekly_offers import interchange_offer_open

MM3 = "mm-current-3"
C, T, S = ShapeType.CIRCLE, ShapeType.TRIANGLE, ShapeType.RECT
LONDON_PHASES = (
    (7, 0.0, (C, C, C, T, T)),
    (13, 0.25, (C, C, C, C, C, T, T, S, SPECIAL)),
    (16, 0.5, (C, C, C, C, C, T, T, S, SPECIAL, SPECIAL)),
)


class TestPresetValues(unittest.TestCase):
    def test_the_preset_is_registered_newest_last(self):
        self.assertEqual(list(RULES_PRESETS)[:3], ["mm-current-1", "mm-current-2", MM3])

    def test_it_is_mm_current_2_plus_londons_clock_timer_schedule_and_offers(self):
        preset = resolve_rules_preset(MM3)
        second = resolve_rules_preset("mm-current-2")
        self.assertEqual((preset.map_id, preset.map_definition_version), ("classic", 3))
        self.assertEqual(preset.config_pins, second.config_pins)
        rules = preset.ruleset
        for field in (
            "initial_lines",
            "line_cap",
            "initial_locomotives",
            "tunnel_budget",
            "currency",
            "weekly_locomotive",
            "tunnel_offer_grant",
        ):
            self.assertEqual(getattr(rules, field), getattr(second.ruleset, field))
        self.assertEqual(rules.week_length_steps, 7 * 20 * 60)
        self.assertEqual(rules.overcrowding_limit_ms, 45_000)
        self.assertEqual(
            dict(rules.offer_weights),
            {"new_line": 1.0, "tunnel": 0.4, "carriage": 1.0, "interchange": 0.5},
        )
        self.assertEqual(rules.interchange_first_week, 3)
        self.assertEqual(rules.interchange_max, 2)

    def test_the_map_carries_londons_schedule(self):
        classic = maps.resolve_map("classic", 3)
        self.assertEqual(classic.station_schedule, LONDON_PHASES)
        self.assertEqual(
            classic.unique_shape_types,
            (
                ShapeType.PENTAGON,
                ShapeType.DIAMOND,
                ShapeType.STAR,
                ShapeType.CROSS,
            ),
        )
        self.assertEqual(DAY_LENGTH_STEPS, 20 * 60)


class TestClockAndTimer(unittest.TestCase):
    def test_the_overcrowding_limit_is_45_seconds(self):
        env = make_env(MM3)
        self.assertEqual(env.mediator.station_overcrowding_limit_ms, 45_000)
        self.assertEqual(
            env.observe()["structured"]["overcrowding"]["limit_ms"], 45_000
        )
        require_canonical_overcrowding(env.mediator, "record a playthrough")

    def test_a_week_is_seven_twenty_second_days(self):
        env = make_env(MM3)
        self.assertEqual(env.mediator.week_length_steps, 8400)
        env.mediator.steps = 8399
        self.assertEqual(env.mediator.week_index, 0)
        env.step({"type": "noop"})
        self.assertTrue(env.mediator.is_week_boundary_pending)
        self.assertEqual(env.mediator.week_index, 1)

    def test_earlier_presets_keep_their_twenty_second_week_and_40_second_timer(self):
        for name in ("mm-current-1", "mm-current-2"):
            env = make_env(name)
            self.assertEqual(env.mediator.week_length_steps, 1200, name)
            self.assertEqual(env.mediator.station_overcrowding_limit_ms, 40_000, name)


class TestStationSchedule(unittest.TestCase):
    def _shapes(self, seed):
        env = make_env(MM3, seed=seed)
        return [station.shape.type for station in env.mediator.all_stations]

    def test_shapes_are_dealt_from_each_phase_bag_in_turn(self):
        for seed in range(5):
            shapes = self._shapes(seed)
            self.assertEqual(sorted(shapes[:3], key=lambda s: s.value), [S, C, T])
            self.assertEqual(Counter(shapes[3:8]), Counter({C: 3, T: 2}))
            phase_two = Counter(shapes[8:17])
            self.assertEqual((phase_two[C], phase_two[T], phase_two[S]), (5, 2, 1))
            self.assertEqual(sum(phase_two.values()), 9)

    def test_each_special_appears_at_most_once(self):
        specials = set(maps.resolve_map("classic", 3).unique_shape_types)
        for seed in range(20):
            drawn = [s for s in self._shapes(seed) if s in specials]
            self.assertEqual(len(drawn), len(set(drawn)), seed)
            self.assertGreaterEqual(len(drawn), 1, seed)

    def test_stations_open_over_time_not_by_deliveries(self):
        steps = unlock_steps(LONDON_PHASES, total=20, initial=3, rng=random.Random(4))
        self.assertEqual(len(steps), 17)
        self.assertEqual(steps, sorted(steps))
        week_one = 7 * DAY_LENGTH_STEPS
        self.assertEqual(sum(1 for s in steps if s <= week_one), 5)
        self.assertEqual(steps[4], week_one)

        env = make_env(MM3)
        mediator = env.mediator
        self.assertEqual(mediator.unlocked_num_stations, 3)
        first = mediator.station_unlock_steps[0]
        mediator.steps = first - 1
        env.step({"type": "noop"})
        self.assertEqual(mediator.unlocked_num_stations, 4)
        self.assertEqual(len(mediator.stations), 4)
        mediator._progression.deliveries = 10_000
        mediator.update_unlocked_num_stations()
        self.assertEqual(mediator.unlocked_num_stations, 4)

    def test_randomness_moves_a_spawn_only_within_its_slot(self):
        for seed in range(30):
            steps = unlock_steps(
                LONDON_PHASES, total=20, initial=3, rng=random.Random(seed)
            )
            slot = 13 * DAY_LENGTH_STEPS / 9
            start = 7 * DAY_LENGTH_STEPS
            for k, step in enumerate(steps[5:14]):
                self.assertLessEqual(
                    abs(step - (start + slot * (k + 1))), 0.25 * slot / 2 + 1
                )


class TestWeightedOffers(unittest.TestCase):
    WEIGHTS = (
        ("new_line", 1.0),
        ("tunnel", 0.4),
        ("carriage", 1.0),
        ("interchange", 0.5),
    )

    def test_offers_follow_londons_weights(self):
        counts = Counter()
        for seed in range(4000):
            for offer in generate_offers(
                random.Random(seed),
                count=1,
                tunnels_bounded=True,
                interchange_available=True,
                locomotive_offered=False,
                weights=self.WEIGHTS,
            ):
                counts[offer.kind.value] += 1
        self.assertAlmostEqual(counts["tunnel"] / counts["carriage"], 0.4, delta=0.06)
        self.assertAlmostEqual(
            counts["interchange"] / counts["new_line"], 0.5, delta=0.07
        )

    def test_two_offers_are_still_distinct(self):
        for seed in range(200):
            kinds = [
                o.kind
                for o in generate_offers(
                    random.Random(seed),
                    count=2,
                    tunnels_bounded=False,
                    interchange_available=True,
                    locomotive_offered=False,
                    weights=self.WEIGHTS,
                )
            ]
            self.assertEqual(len(set(kinds)), 2)

    def test_unweighted_draws_are_unchanged(self):
        for seed in range(50):
            self.assertEqual(
                generate_offers(random.Random(seed), count=2, tunnels_bounded=True),
                generate_offers(
                    random.Random(seed), count=2, tunnels_bounded=True, weights=None
                ),
            )

    def _offers_at_boundary(self, seed, boundary):
        env = make_env(MM3, seed=seed)
        env.mediator.steps = boundary * 8400 - 1
        env.step({"type": "noop"})
        self.assertTrue(env.mediator.is_week_boundary_pending)
        return env, {o.kind for o in env.mediator.current_offers}

    def test_interchange_first_appears_at_the_boundary_that_starts_week_three(self):
        # Weeks are numbered from 1 as the game shows them: the first boundary starts
        # week 2, so the game's "week 3" is the second boundary.
        first = set()
        second = set()
        for seed in range(40):
            first |= self._offers_at_boundary(seed, 1)[1]
            second |= self._offers_at_boundary(seed, 2)[1]
        self.assertNotIn(OfferKind.INTERCHANGE, first)
        self.assertIn(OfferKind.INTERCHANGE, second)

    def test_interchange_stops_at_two_banked_or_placed(self):
        env, _ = self._offers_at_boundary(0, 2)
        mediator = env.mediator
        self.assertTrue(interchange_offer_open(mediator))
        mediator.interchange_inventory = 1
        mediator.stations[0].is_interchange = True
        self.assertFalse(interchange_offer_open(mediator))


class TestReviewRegressions(unittest.TestCase):
    def test_a_jittered_deadline_never_crosses_back_over_a_phase_boundary(self):
        schedule = ((100, 1.0, (C,)), (1, 0.0, (C,) * 10))
        for seed in range(40):
            steps = unlock_steps(schedule, total=14, initial=3, rng=random.Random(seed))
            self.assertEqual(steps, sorted(steps), seed)

    def test_bad_offer_weights_are_refused_before_any_draw(self):
        for bad in (-1, 0, float("inf"), True):
            rng = random.Random(1)
            state = rng.getstate()
            with self.assertRaisesRegex(ValueError, f"'new_line' is {bad!r}.*positive"):
                generate_offers(
                    rng,
                    count=1,
                    tunnels_bounded=False,
                    locomotive_offered=False,
                    weights=(("new_line", bad), ("carriage", 2.0)),
                )
            self.assertEqual(rng.getstate(), state)

    def test_the_digest_covers_the_schedules_opening_steps(self):
        from state_digest import state_digest

        env = make_env(MM3)
        before = state_digest(env.mediator)
        env.mediator.station_unlock_steps = tuple(
            s + 100 for s in env.mediator.station_unlock_steps
        )
        self.assertNotEqual(state_digest(env.mediator), before)

    def test_naming_the_presets_own_map_keeps_its_schedule(self):
        from harness.game import new_env

        env = new_env(1, "classic", rules_preset=MM3)
        self.assertEqual(env.mediator.map_definition.map_definition_version, 3)
        river = new_env(1, "river", rules_preset=MM3)
        self.assertIsNone(river.mediator.map_definition.station_schedule)

    def test_a_map_without_a_schedule_is_briefed_as_delivery_driven(self):
        from harness.prompt import system_prompt

        timed = system_prompt(MM3)
        by_deliveries = system_prompt(MM3, timed_stations=False)
        self.assertIn("whatever you deliver", timed)
        self.assertNotIn("whatever you deliver", by_deliveries)
        self.assertIn("as total deliveries grow", by_deliveries)
        self.assertIn("reaches 45 s", by_deliveries)


class TestWeekSurfacesAndValidation(unittest.TestCase):
    def test_the_hud_week_dial_uses_the_presets_week(self):
        from rendering.hud_renderer import day_name, week_progress

        env = make_env(MM3)
        env.mediator.steps = 4200
        self.assertAlmostEqual(week_progress(env.mediator), 0.5)
        # Day two of a 20 s-day week; a 1200-step legacy week would be back on day one.
        env.mediator.steps = 1300
        self.assertEqual(day_name(env.mediator), "TUE")
        legacy = make_env("mm-current-2")
        legacy.mediator.steps = 1300
        self.assertEqual(day_name(legacy.mediator), "MON")

    def test_the_rejection_names_the_presets_next_boundary(self):
        env = make_env(MM3)
        _, _, _, info = env.step({"type": "choose_offer", "offer_index": 0})
        self.assertIn("next boundary is at step 8400", info["rejection"])

    def test_bad_weekly_ruleset_values_are_refused_naming_the_field(self):
        from dataclasses import replace

        rules = resolve_rules_preset(MM3).ruleset
        for change, message in (
            ({"week_length_steps": 0}, "week_length_steps is 0"),
            ({"overcrowding_limit_ms": -5}, "overcrowding_limit_ms is -5"),
            ({"offer_weights": (("tunels", 1.0),)}, "unknown kind 'tunels'"),
            ({"offer_weights": (("carriage", 1.0), ("carriage", 2.0))}, "twice"),
            ({"offer_weights": (("carriage", 0.0),)}, "'carriage' is 0.0"),
        ):
            with self.subTest(change), self.assertRaisesRegex(ValueError, message):
                replace(rules, **change)

    def test_an_opening_deal_that_disagrees_with_the_opening_stations_is_refused(self):
        from dataclasses import replace

        from mediator import Mediator

        two = replace(
            maps.resolve_map("classic", 3),
            opening_shape_types=(ShapeType.CIRCLE, ShapeType.TRIANGLE),
        )
        with self.assertRaisesRegex(ValueError, "deals 2 opening shapes.*opens 3"):
            Mediator(seed=1, map_definition=two)


if __name__ == "__main__":
    unittest.main()
