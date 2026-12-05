"""The ``mm-current-2`` rules preset: starting inventory and weekly economy.

Three lines, three locomotives and three tunnels (on maps with water) at the start, a
seven-line cap, no line credits, and a free locomotive every week plus a choice of two
distinct offers from {New Line below the cap, +1 Carriage, +2 Tunnels, Interchange}.
Rendering, replay and the frozen fixture are in ``test_rules_preset_2_surfaces.py``.
"""

from __future__ import annotations

import os
import random
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import config
import maps
from env import MiniMetroEnv
from offers import OfferKind, generate_offers
from progression import NetworkProgression
from rules_presets import RULES_PRESETS, resolve_rules_preset
from ruleset import LEGACY_RULESET, Ruleset
from tests.game.rules_preset_2_support import (
    MM2,
    make_env,
    offer_kinds,
    run_to_boundary,
)


class TestPresetRegistration(unittest.TestCase):
    def test_the_preset_is_registered_beside_the_frozen_first_one(self):
        self.assertEqual(list(RULES_PRESETS)[:2], ["mm-current-1", MM2])
        preset = resolve_rules_preset(MM2)
        first = resolve_rules_preset("mm-current-1")
        self.assertEqual(first.ruleset, LEGACY_RULESET)
        for field in ("map_id", "map_definition_version", "line_geometry"):
            self.assertEqual(getattr(preset, field), getattr(first, field), field)
        self.assertEqual(preset.game_over_rule, first.game_over_rule)
        self.assertTrue(preset.weekly_offers)

    def test_every_rule_value_is_pinned(self):
        # Pin the starting inventory and weekly rewards. Rule changes require a new
        # preset version so existing replays retain their behavior.
        self.assertEqual(
            resolve_rules_preset(MM2).ruleset,
            Ruleset(
                name=MM2,
                initial_lines=3,
                line_cap=7,
                path_unlock_milestones=(0, 0, 0, 0, 0, 0, 0),
                initial_locomotives=3,
                tunnel_budget=3,
                currency=False,
                weekly_locomotive=True,
                new_line_only_below_cap=True,
                palette_line_colors=True,
                tunnel_offer_grant=2,
            ),
        )

    def test_the_config_pins_are_the_first_presets_and_match_config(self):
        preset = resolve_rules_preset(MM2)
        preset.assert_config_matches()
        self.assertEqual(
            dict(preset.config_pins),
            dict(resolve_rules_preset("mm-current-1").config_pins),
        )

    def test_week_length_and_spawning_are_untouched(self):
        # Phase 2b (timing) waits on the user's measurements.
        pins = resolve_rules_preset(MM2).config_pins
        self.assertEqual(pins["WEEK_LENGTH_STEPS"], 1200)
        self.assertEqual(pins["passenger_spawning_interval_step"], 900)
        self.assertEqual(pins["station_unlock_first_increment"], 10)
        self.assertEqual(pins["OFFERS_PER_WEEK"], 2)

    def test_config_drift_is_named_under_the_new_preset_too(self):
        with patch.object(config, "carriage_capacity", 7):
            with self.assertRaisesRegex(
                ValueError, r"carriage_capacity is 7 but mm-current-2"
            ):
                MiniMetroEnv(rules_preset=MM2)

    def test_the_valid_names_list_both(self):
        with self.assertRaisesRegex(
            ValueError, r"valid presets: mm-current-1, mm-current-2, mm-current-3"
        ):
            MiniMetroEnv(rules_preset="mm-current-99")

    def test_a_bad_ruleset_is_refused_with_what_would_fix_it(self):
        with self.assertRaisesRegex(ValueError, r"one milestone per line"):
            Ruleset(name="x", line_cap=7, path_unlock_milestones=(0, 0))
        with self.assertRaisesRegex(ValueError, r"initial_lines 9 must be between"):
            Ruleset(name="x", line_cap=7, initial_lines=9)


class TestStartingResources(unittest.TestCase):
    def test_three_lines_three_locomotives_two_carriages(self):
        env = make_env()
        mediator = env.mediator
        self.assertEqual(mediator.unlocked_num_paths, 3)
        self.assertEqual(mediator.num_paths, 7)
        self.assertEqual(
            [button.is_locked for button in mediator.path_buttons],
            [False, False, False, True, True, True, True],
        )
        fleet = env.observe()["structured"]["fleet"]
        self.assertEqual(fleet["locomotives_total"], 3)
        self.assertEqual(fleet["locomotives_available"], 3)
        self.assertEqual(fleet["carriages_total"], 2)

    def test_three_lines_can_be_built_and_a_fourth_cannot(self):
        env = make_env()
        for index in range(3):
            self.assertTrue(
                env.step({"type": "create_path", "stations": [0, 1], "loop": False})[3][
                    "action_ok"
                ],
                index,
            )
        info = env.step({"type": "create_path", "stations": [1, 2], "loop": False})[3]
        self.assertFalse(info["action_ok"])
        self.assertIn("weekly New Line offer", info["rejection"])
        self.assertNotIn("buy a line", info["rejection"])

    def test_water_maps_start_with_three_tunnels_open_maps_stay_unbounded(self):
        for definition in (maps.RIVER, maps.DELTA, maps.LAKE):
            with self.subTest(definition.map_id):
                env = make_env(map_definition=definition)
                tunnels = env.observe()["structured"]["tunnels"]
                self.assertEqual(tunnels["total"], 3)
                self.assertEqual(tunnels["available"], 3)
        classic = make_env().observe()["structured"]["tunnels"]
        self.assertIsNone(classic["total"])

    def test_the_first_preset_keeps_its_own_map_budgets(self):
        env = make_env("mm-current-1", map_definition=maps.DELTA)
        self.assertEqual(env.mediator.num_tunnels, 4)

    def test_the_tunnel_gate_enforces_the_three_not_the_maps_four(self):
        # Delta's own budget is 4; a full-span line crosses both channels (2 tunnels).
        for preset, expected_third_ok in (("mm-current-1", True), (MM2, False)):
            with self.subTest(preset):
                env = make_env(preset, seed=2, map_definition=maps.DELTA)
                mediator = env.mediator
                mediator.deliveries = 10**5
                mediator.update_unlocked_num_stations()
                left = [
                    i for i, s in enumerate(mediator.stations) if s.position.left < 560
                ]
                right = [
                    i for i, s in enumerate(mediator.stations) if s.position.left > 1360
                ]
                self.assertTrue(left and right, "seed 2 must have both banks")
                span = [left[0], right[0]]
                if preset == "mm-current-1":
                    mediator.purchased_num_paths = 4
                    mediator.update_unlocked_num_paths()
                results = [
                    env.step({"type": "create_path", "stations": span, "loop": False})[
                        3
                    ]["action_ok"]
                    for _ in range(2)
                ]
                self.assertTrue(results[0], "2 tunnels fit either budget")
                # The second span needs 2 more tunnels: 4 total fits Delta's 4, not 3.
                self.assertEqual(results[1], expected_third_ok)


class TestNoCurrency(unittest.TestCase):
    def play(self, env: MiniMetroEnv, steps: int = 2400) -> int:
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        total_reward = 0
        for _ in range(steps):
            if env.mediator.is_week_boundary_pending:
                env.step({"type": "choose_offer", "offer_index": 0})
            total_reward += env.step()[1]
        return total_reward

    def test_deliveries_earn_no_credits_and_the_score_is_the_deliveries(self):
        env = make_env(seed=5)
        reward = self.play(env)
        structured = env.observe()["structured"]
        self.assertGreater(structured["deliveries"], 0)
        self.assertEqual(env.mediator.line_credits, 0)
        self.assertEqual(structured["score"], structured["deliveries"])
        self.assertNotIn("line_credits", structured)
        self.assertEqual(reward, structured["deliveries"])

    def test_the_first_preset_still_earns_and_reports_credits(self):
        env = make_env("mm-current-1", seed=5)
        self.play(env)
        structured = env.observe()["structured"]
        self.assertEqual(structured["line_credits"], structured["deliveries"])
        self.assertEqual(structured["score"], structured["line_credits"])

    def test_buy_line_is_refused_with_where_lines_come_from(self):
        env = make_env()
        info = env.step({"type": "buy_line"})[3]
        self.assertFalse(info["action_ok"])
        reason = info["rejection"]
        self.assertIn("mm-current-2", reason)
        self.assertIn("no currency", reason)
        self.assertIn("weekly New Line offers", reason)
        self.assertIn("3 of 7 lines are unlocked", reason)
        self.assertEqual(env.mediator.unlocked_num_paths, 3)
        # Even with a stocked credit counter nothing can be bought.
        env.mediator.line_credits = 10**6
        self.assertFalse(
            env.step({"type": "buy_line", "path_index": 3})[3]["action_ok"]
        )
        self.assertEqual(env.mediator.unlocked_num_paths, 3)

    def test_clicking_a_locked_line_button_buys_nothing(self):
        from event.mouse import MouseEvent
        from event.type import MouseEventType

        env = make_env()
        mediator = env.mediator
        mediator.line_credits = 10**6
        mediator.prepare_layout(1920, 1080)
        button = mediator.path_buttons[3]
        self.assertTrue(button.is_locked)
        for kind in (MouseEventType.MOUSE_DOWN, MouseEventType.MOUSE_UP):
            mediator.react_mouse_event(MouseEvent(kind, button.position))
        self.assertTrue(button.is_locked)
        self.assertEqual(mediator.unlocked_num_paths, 3)
        self.assertEqual(mediator.line_credits, 10**6, "nothing was spent either")
        self.assertIsNone(mediator.get_purchase_price_for_path_button_idx(3))

    def test_buy_line_at_the_cap_says_every_line_is_unlocked(self):
        env = make_env()
        env.mediator.purchased_num_paths = 7
        env.mediator.update_unlocked_num_paths()
        reason = env.step({"type": "buy_line"})[3]["rejection"]
        self.assertIn("all 7 lines are already unlocked", reason)

    def test_the_line_credit_reward_mode_is_refused(self):
        with self.assertRaisesRegex(
            ValueError, r"line_credits_delta.*no line credits.*reward_mode='deliveries'"
        ):
            MiniMetroEnv(rules_preset=MM2, reward_mode="line_credits_delta")
        env = make_env()
        with self.assertRaisesRegex(ValueError, "no line credits"):
            env.reward_mode = "line_credits_delta"
        env.reward_mode = "deliveries"

    def test_progression_without_currency_cannot_purchase_or_earn(self):
        progression = NetworkProgression(
            num_paths=7,
            path_unlock_milestones=[0] * 7,
            num_stations=20,
            initial_num_stations=3,
            station_unlock_milestones=[10],
            initial_lines=3,
            currency=False,
        )
        progression.line_credits = 10**6
        self.assertIsNone(progression.get_next_path_button_idx_to_purchase())
        self.assertIsNone(progression.get_purchase_price_for_path_button_idx(3))
        self.assertFalse(progression.can_purchase_path_button_idx(3))
        progression.record_delivery()
        self.assertEqual(progression.deliveries, 1)
        self.assertEqual(progression.line_credits, 10**6)
        self.assertEqual(progression.purchased_num_paths, 3)
        self.assertTrue(progression.grant_free_path())


class TestWeeklyEconomy(unittest.TestCase):
    def test_each_boundary_grants_a_locomotive_before_the_offers(self):
        env = make_env()
        self.assertEqual(env.mediator.num_metros, 3)
        run_to_boundary(env)
        self.assertEqual(env.mediator.num_metros, 4)
        self.assertEqual(env.observe()["structured"]["fleet"]["locomotives_total"], 4)
        self.assertEqual(len(env.mediator.current_offers), 2)
        self.assertTrue(
            env.step({"type": "choose_offer", "offer_index": 0})[3]["action_ok"]
        )
        self.assertEqual(env.mediator.num_metros, 4, "choosing grants no locomotive")
        run_to_boundary(env)
        self.assertEqual(env.mediator.num_metros, 5)
        self.assertEqual(env.mediator.week_index, 2)

    def test_the_locomotive_is_granted_once_per_boundary_not_per_step(self):
        env = make_env()
        run_to_boundary(env)
        for _ in range(50):  # held: further steps do not advance or regrant
            env.step({"type": "noop"})
        self.assertEqual(env.mediator.num_metros, 4)

    def test_the_locomotive_is_never_an_offer_and_offers_are_distinct(self):
        seen: set[str] = set()
        for seed in range(12):
            env = make_env(seed=seed)
            for _ in range(3):
                run_to_boundary(env)
                kinds = offer_kinds(env)
                self.assertEqual(len(kinds), 2, (seed, kinds))
                self.assertEqual(len(set(kinds)), 2, (seed, kinds))
                self.assertNotIn("locomotive", kinds)
                self.assertNotIn("tunnel", kinds, "classic has no water")
                seen.update(kinds)
                env.step({"type": "choose_offer", "offer_index": 0})
        self.assertEqual(seen, {"new_line", "carriage", "interchange"})

    def test_the_first_preset_still_offers_the_locomotive(self):
        seen: set[str] = set()
        for seed in range(12):
            env = make_env("mm-current-1", seed=seed)
            run_to_boundary(env)
            self.assertEqual(env.mediator.num_metros, 4, "no free locomotive")
            seen.update(offer_kinds(env))
        self.assertIn("locomotive", seen)

    def test_new_line_unlocks_the_next_line_for_free(self):
        for seed in range(30):
            env = make_env(seed=seed)
            run_to_boundary(env)
            if "new_line" not in offer_kinds(env):
                continue
            index = offer_kinds(env).index("new_line")
            self.assertTrue(
                env.step({"type": "choose_offer", "offer_index": index})[3]["action_ok"]
            )
            self.assertEqual(env.mediator.unlocked_num_paths, 4)
            self.assertFalse(env.mediator.path_buttons[3].is_locked)
            self.assertEqual(env.mediator.line_credits, 0)
            return
        self.fail("no New Line offer in 30 seeds")

    def test_new_line_leaves_the_pool_at_the_cap_and_is_back_below_it(self):
        def kinds_for(purchased: int) -> set[str]:
            found: set[str] = set()
            for seed in range(25):
                env = make_env(seed=seed)
                env.mediator.purchased_num_paths = purchased
                env.mediator.update_unlocked_num_paths()
                run_to_boundary(env)
                found.update(offer_kinds(env))
            return found

        self.assertNotIn("new_line", kinds_for(7))
        self.assertIn("new_line", kinds_for(6))

    def test_lines_stop_at_seven(self):
        env = make_env()
        for expected in (4, 5, 6, 7, 7):
            env.mediator._grant_free_line()
            self.assertEqual(env.mediator.unlocked_num_paths, expected)

    def test_a_tunnel_offer_grants_two_on_a_water_map_and_says_so(self):
        for seed in range(40):
            env = make_env(seed=seed, map_definition=maps.RIVER)
            run_to_boundary(env)
            if "tunnel" not in offer_kinds(env):
                continue
            index = offer_kinds(env).index("tunnel")
            self.assertEqual(env.mediator.current_offers[index].label, "+2 Tunnels")
            self.assertEqual(env.mediator.num_tunnels, 3)
            env.step({"type": "choose_offer", "offer_index": index})
            self.assertEqual(env.mediator.tunnel_bonus, 2)
            self.assertEqual(env.mediator.num_tunnels, 5)
            self.assertEqual(env.observe()["structured"]["tunnels"]["available"], 5)
            return
        self.fail("no Tunnel offer in 40 seeds")

    def test_a_carriage_offer_adds_one_and_an_interchange_banks_one(self):
        env = make_env(seed=2)
        before = env.mediator.num_carriages
        found = set()
        for _ in range(6):
            run_to_boundary(env)
            kinds = offer_kinds(env)
            pick = "carriage" if "carriage" in kinds else kinds[0]
            found.add(pick)
            banked = env.mediator.interchange_inventory
            env.step({"type": "choose_offer", "offer_index": kinds.index(pick)})
            if pick == "carriage":
                self.assertEqual(env.mediator.num_carriages, before + 1)
                return
            if pick == "interchange":
                self.assertEqual(env.mediator.interchange_inventory, banked + 1)
        self.fail(f"no carriage offer in six weeks (took {found})")

    def test_generate_offers_pool_rules(self):
        every = generate_offers(
            random.Random(0),
            count=4,
            tunnels_bounded=True,
            interchange_available=True,
            locomotive_offered=False,
            tunnel_grant=2,
        )
        self.assertEqual(
            {offer.kind for offer in every},
            {
                OfferKind.NEW_LINE,
                OfferKind.CARRIAGE,
                OfferKind.TUNNEL,
                OfferKind.INTERCHANGE,
            },
        )
        self.assertEqual(
            [o.label for o in every if o.kind is OfferKind.TUNNEL], ["+2 Tunnels"]
        )
        capped = generate_offers(
            random.Random(0),
            count=4,
            tunnels_bounded=False,
            locomotive_offered=False,
            new_line_offered=False,
        )
        self.assertEqual([o.kind for o in capped], [OfferKind.CARRIAGE])

    def test_legacy_offer_generation_is_unchanged_by_the_new_keywords(self):
        for seed in range(20):
            legacy = generate_offers(
                random.Random(seed),
                count=2,
                tunnels_bounded=True,
                interchange_available=True,
            )
            explicit = generate_offers(
                random.Random(seed),
                count=2,
                tunnels_bounded=True,
                interchange_available=True,
                locomotive_offered=True,
                new_line_offered=True,
                tunnel_grant=1,
            )
            self.assertEqual(legacy, explicit)
            self.assertEqual(
                [o.label for o in legacy if o.kind is OfferKind.TUNNEL]
                or ["+1 Tunnel"],
                [o.label for o in explicit if o.kind is OfferKind.TUNNEL]
                or ["+1 Tunnel"],
            )


class TestLegacyStartIsUnchanged(unittest.TestCase):
    def test_the_first_preset_and_the_default_env_start_as_before(self):
        for env in (make_env("mm-current-1"), MiniMetroEnv()):
            if env.mediator.steps == 0 and env.rules_preset is None:
                env.reset(seed=1)
            mediator = env.mediator
            self.assertEqual(mediator.unlocked_num_paths, 1)
            self.assertEqual(mediator.num_paths, 4)
            self.assertEqual(mediator.num_metros, 4)
            self.assertEqual(len(mediator.path_buttons), 4)
            self.assertIn("line_credits", env.observe()["structured"])
            self.assertEqual(mediator.score, mediator.line_credits)
            self.assertEqual(mediator.path_purchase_prices, [90, 210, 350])

    def test_the_first_preset_still_buys_lines_with_credits(self):
        env = make_env("mm-current-1")
        env.mediator.line_credits = 90
        self.assertTrue(env.step({"type": "buy_line"})[3]["action_ok"])
        self.assertEqual(env.mediator.unlocked_num_paths, 2)


if __name__ == "__main__":
    unittest.main()
