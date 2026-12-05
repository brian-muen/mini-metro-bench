"""The canonical rules preset: one named, versioned bundle of the current rules."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import unittest
from unittest.mock import patch

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import numpy as np

import config
import maps
from env import MiniMetroEnv
from rules_presets import (
    CONFIG_NOT_PINNED_NAMES,
    CONFIG_NOT_PINNED_PATTERN,
    CURRENT_RULES_PRESET,
    RULES_PRESETS,
    resolve_rules_preset,
)

_LEGACY_ARRAY_KEYS = {
    "station_positions",
    "station_shape_types",
    "station_passenger_counts",
    "path_station_indices",
    "path_is_looped",
    "metro_positions",
    "metro_path_indices",
    "passenger_destination_types",
    "passenger_station_indices",
    "passenger_metro_indices",
}


def _equal(a, b) -> bool:
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and (a == b).all()
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


class TestPresetRegistry(unittest.TestCase):
    def test_mm_current_1_pins_the_rules_it_was_published_with(self):
        # CURRENT_RULES_PRESET moves to each new preset; mm-current-1 never changes.
        self.assertIn(CURRENT_RULES_PRESET, RULES_PRESETS)
        preset = resolve_rules_preset("mm-current-1")
        self.assertEqual(preset.name, "mm-current-1")
        self.assertEqual(preset.map_definition(), maps.CLASSIC)
        self.assertEqual(preset.map_definition().map_definition_version, 2)
        self.assertEqual(preset.line_geometry, "octilinear")
        self.assertEqual(preset.game_over_rule, "overcrowding")
        self.assertTrue(preset.weekly_offers)

    def test_the_pinned_config_matches_the_live_config(self):
        resolve_rules_preset("mm-current-1").assert_config_matches()

    def test_an_unknown_preset_is_rejected_with_the_valid_names(self):
        with self.assertRaisesRegex(
            ValueError,
            r"unknown rules preset 'mm-current-99'.*valid presets: mm-current-1",
        ):
            MiniMetroEnv(rules_preset="mm-current-99")
        with self.assertRaisesRegex(ValueError, "unknown rules preset None"):
            resolve_rules_preset(None)

    def test_a_drifted_config_constant_is_named_and_the_fix_is_a_new_preset(self):
        with patch.object(config, "WEEK_LENGTH_STEPS", 600):
            with self.assertRaisesRegex(
                ValueError, r"WEEK_LENGTH_STEPS is 600 but mm-current-1.*new preset"
            ):
                MiniMetroEnv(rules_preset="mm-current-1")

    def test_every_gameplay_constant_is_pinned_and_new_ones_must_be_classified(self):
        # Fails when config.py gains a constant that is neither pinned by the preset
        # nor named presentation-only: decide which it is (a gameplay constant needs a
        # pin, and a changed value needs a new preset version).
        preset = resolve_rules_preset("mm-current-1")
        unclassified = [
            name
            for name in dir(config)
            if not name.startswith("_")
            and not callable(getattr(config, name))
            and type(getattr(config, name)).__name__ != "module"
            and name not in preset.config_pins
            and name not in CONFIG_NOT_PINNED_NAMES
            and not CONFIG_NOT_PINNED_PATTERN.match(name)
        ]
        self.assertEqual(unclassified, [])
        pinned_and_presentational = [
            name for name in preset.config_pins if CONFIG_NOT_PINNED_PATTERN.match(name)
        ]
        self.assertEqual(pinned_and_presentational, [])

    def test_drift_in_any_gameplay_constant_is_named(self):
        # Review 1, MAJOR 3: the first draft pinned 14 constants and let these slip.
        drifted = {
            "metro_speed_per_ms": 0.2,
            "metro_capacity": 7,
            "station_capacity": 13,
            "overdue_passenger_threshold": 3,
            "path_unlock_milestones": [0, 90, 300, 700],
            "station_unique_spawn_chance": 0.5,
            "line_bend_setback": 41,
            "carriage_capacity": 5,
            "station_common_shape_weights": ((maps.CLASSIC.shape_types[0], 0.5),),
        }
        preset = resolve_rules_preset("mm-current-1")
        for name, value in drifted.items():
            with self.subTest(name), patch.object(config, name, value):
                with self.assertRaisesRegex(
                    ValueError, f"{name} is .* but mm-current-1"
                ):
                    preset.assert_config_matches()

    def test_registered_presets_keep_their_published_names(self):
        self.assertEqual(
            list(RULES_PRESETS),
            [
                "mm-current-1",
                "mm-current-2",
                "mm-current-3",
                "mm-current-4",
                "mm-current-5",
                "mm-current-6",
                "mm-current-7",
                "mm-current-8",
                "mm-current-9",
                "mm-current-10",
                "mm-current-11",
                "mm-current-12",
                "mini-metro-env",
            ],
        )


class TestPresetEnv(unittest.TestCase):
    def test_the_preset_configures_every_rule(self):
        env = MiniMetroEnv(rules_preset="mm-current-1")
        env.reset(seed=1)
        self.assertEqual(env.rules_preset.name, "mm-current-1")
        self.assertEqual(env.mediator.map_definition, maps.CLASSIC)
        self.assertEqual(env.mediator.line_geometry, "octilinear")
        self.assertEqual(env.mediator.game_over_rule, "overcrowding")
        self.assertTrue(env.mediator.week_calendar)
        self.assertTrue(env.mediator.interchange_offers_enabled)

    def test_the_preset_survives_every_reset(self):
        env = MiniMetroEnv(rules_preset="mm-current-1")
        env.reset(seed=1)
        env.reset(seed=2)
        self.assertEqual(env.mediator.map_definition, maps.CLASSIC)
        self.assertTrue(env.mediator.week_calendar)

    def test_options_that_contradict_the_preset_are_rejected(self):
        with self.assertRaisesRegex(ValueError, r"line_geometry='straight'.*fixes"):
            MiniMetroEnv(rules_preset="mm-current-1", line_geometry="straight")
        with self.assertRaisesRegex(ValueError, r"weekly_offers=False.*fixes"):
            MiniMetroEnv(rules_preset="mm-current-1", weekly_offers=False)
        MiniMetroEnv(
            rules_preset="mm-current-1", line_geometry="octilinear", weekly_offers=True
        )

    def test_a_map_can_override_the_preset_and_resets_keep_it(self):
        env = MiniMetroEnv(rules_preset="mm-current-1", map_definition=maps.RIVER)
        env.reset(seed=3)
        self.assertEqual(env.mediator.map_definition, maps.RIVER)

    def test_the_constructor_map_is_what_reset_builds(self):
        env = MiniMetroEnv(map_definition=maps.CLASSIC)
        env.reset(seed=3)
        self.assertEqual(env.mediator.map_definition, maps.CLASSIC)
        env.reset(seed=3, map_definition=maps.LAKE)
        self.assertEqual(env.mediator.map_definition, maps.LAKE)


_ENTITY_ID = re.compile(
    r"(Station|Passenger|Path|Metro|Carriage)-[2-9A-HJ-NP-Za-km-z]{22}"
)


def _observation_hash(observation) -> str:
    text = json.dumps(observation["structured"], default=str)
    ordinals: dict[str, str] = {}
    text = _ENTITY_ID.sub(
        lambda m: ordinals.setdefault(m.group(0), f"{m.group(1)}#{len(ordinals)}"),
        text,
    )
    digest = hashlib.sha256(text.encode())
    for key in sorted(observation["arrays"]):
        value = observation["arrays"][key]
        if isinstance(value, list):
            for item in value:
                digest.update(np.asarray(item).tobytes())
        else:
            digest.update(key.encode())
            digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


class TestDefaultsAreUnchanged(unittest.TestCase):
    def test_a_default_env_observes_exactly_what_it_did_before_presets(self):
        """Hashes taken on origin/main (fbd263b lineage) before this change existed."""

        env = MiniMetroEnv(dt_ms=17)
        seen = [_observation_hash(env.reset(seed=11))]
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
        env.step({"type": "assign_locomotive", "path_index": 0})
        for i in range(1500):
            observation, *_ = env.step({"type": "noop"})
            if i % 500 == 499:
                seen.append(_observation_hash(observation))
        self.assertEqual(
            seen,
            [
                "fbbac26e7b3ddc3f9be4b0bbefb9f8c6976b35fa8f6c1a013872d772757a03a9",
                "c13ab20c3cebb437a58a719152720e111a5fb75d0e9d94e7e4892d6c39ad9761",
                "70020c69c64daf8cee2628a74df526870f6a8d6ecdbe1744ee5819ea757744c5",
                "287953385f96c8b1e800952c668a0cfd04ae56dcbf05e6dabc4289a6733e4ab5",
            ],
        )

    def test_the_default_env_keeps_the_legacy_rules(self):
        env = MiniMetroEnv()
        env.reset(seed=4)
        self.assertIsNone(env.rules_preset)
        self.assertEqual(env.mediator.map_definition, maps.CLASSIC_V1)
        self.assertEqual(env.mediator.line_geometry, "straight")
        self.assertFalse(env.mediator.week_calendar)

    def test_explicit_legacy_options_play_the_same_game_as_the_defaults(self):
        def play(env):
            env.reset(seed=5)
            env.step({"type": "create_path", "stations": [0, 1], "loop": False})
            env.step({"type": "assign_locomotive", "path_index": 0})
            for _ in range(900):
                observation, *_ = env.step({"type": "noop"})
            structured = observation["structured"]
            return (
                structured["time_ms"],
                structured["deliveries"],
                [s["position"] for s in structured["stations"]],
                [s["shape_type"] for s in structured["stations"]],
                [s["passenger_count"] for s in structured["stations"]],
                observation["arrays"],
            )

        default = play(MiniMetroEnv(dt_ms=16))
        explicit = play(
            MiniMetroEnv(
                dt_ms=16,
                weekly_offers=False,
                line_geometry="straight",
                map_definition=maps.CLASSIC_V1,
            )
        )
        self.assertTrue(_equal(default, explicit))

    def test_default_observations_gain_no_new_keys(self):
        env = MiniMetroEnv()
        observation = env.reset(seed=6)
        structured = observation["structured"]
        self.assertNotIn("line_geometry", structured)
        self.assertNotIn("weekly", structured)
        self.assertEqual(set(observation["arrays"]), _LEGACY_ARRAY_KEYS)
        env.step({"type": "create_path", "stations": [0, 1], "loop": False})
        self.assertNotIn("segment_polylines", env.observe()["structured"]["paths"][0])

    def test_weekly_only_env_keeps_its_structured_keys(self):
        observation = MiniMetroEnv(weekly_offers=True).reset(seed=6)
        self.assertNotIn("line_geometry", observation["structured"])


class TestCompleteObservation(unittest.TestCase):
    def setUp(self):
        self.env = MiniMetroEnv(rules_preset="mm-current-1", dt_ms=16)
        self.env.reset(seed=7)

    def test_line_geometry_and_bend_points_are_exposed(self):
        self.env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
        structured = self.env.observe()["structured"]
        self.assertEqual(structured["line_geometry"], "octilinear")
        path = structured["paths"][0]
        polylines = path["segment_polylines"]
        self.assertEqual(len(polylines), 2)
        for polyline in polylines:
            self.assertGreaterEqual(len(polyline), 2)
            for point in polyline:
                self.assertEqual(len(point), 2)
        # The polyline is what the game drives along, taken from the live segments.
        live = self.env.mediator.paths[0].path_segments[0].polyline
        self.assertEqual(polylines[0], [p.to_tuple() for p in live])

    def test_a_looped_path_lists_its_closing_hop(self):
        self.env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        path = self.env.observe()["structured"]["paths"][0]
        self.assertEqual(len(path["segment_polylines"]), 3)

    def test_arrays_carry_overcrowding_and_weekly_state(self):
        arrays = self.env.observe()["arrays"]
        self.assertTrue(_LEGACY_ARRAY_KEYS <= set(arrays))
        stations = len(self.env.mediator.stations)
        self.assertEqual(arrays["station_overcrowding_ms"].shape, (stations,))
        self.assertEqual(
            arrays["station_overcrowding_threshold"].tolist(), [6] * stations
        )
        self.assertEqual(arrays["station_is_interchange"].tolist(), [0] * stations)
        self.assertEqual(arrays["weekly_state"].tolist(), [0, 0, 0])
        self.assertEqual(arrays["weekly_offer_kinds"].tolist(), [])
        self.assertNotIn("tunnels", arrays)  # classic has no tunnel budget

    def test_arrays_report_a_pending_offer_and_a_bounded_maps_tunnels(self):
        env = MiniMetroEnv(rules_preset="mm-current-1", map_definition=maps.RIVER)
        env.reset(seed=7)
        arrays = env.observe()["arrays"]
        total = env.mediator.num_tunnels
        self.assertEqual(arrays["tunnels"].tolist(), [total, 0, total])
        for _ in range(config.WEEK_LENGTH_STEPS + 5):
            if env.mediator.is_week_boundary_pending:
                break
            env.step({"type": "noop"}, dt_ms=16)
        arrays = env.observe()["arrays"]
        self.assertEqual(arrays["weekly_state"][1], 1)
        self.assertEqual(len(arrays["weekly_offer_kinds"]), 2)

    def test_arrays_flag_an_interchange_station(self):
        self.env.mediator.interchange_inventory = 1
        self.assertTrue(
            self.env.step({"type": "place_interchange", "station_index": 1})[3][
                "action_ok"
            ]
        )
        arrays = self.env.observe()["arrays"]
        self.assertEqual(arrays["station_is_interchange"][1], 1)
        self.assertEqual(arrays["station_overcrowding_threshold"][1], 18)
        self.assertEqual(arrays["station_overcrowding_threshold"][0], 6)


if __name__ == "__main__":
    unittest.main()
