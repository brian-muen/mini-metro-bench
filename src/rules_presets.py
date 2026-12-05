"""Versioned, named rules presets: the one configuration experts and training share.

``MiniMetroEnv`` exposes the rules as separate options (map, line geometry, game-over
rule, weekly offers) whose defaults are the legacy rules, kept so every existing user,
test, RL fingerprint and recording stays byte-identical. A preset bundles the current
rules under a name, so an expert record can say which rules it was played under with a
single string and a replay can rebuild exactly them.

Presets are immutable once published: ``mm-current-1`` must keep reproducing its games
forever. A rules change ships as a NEW preset (``mm-current-2``, ...) registered beside
the old one. ``config_pins`` guards the part of a preset that lives in ``config.py``: every gameplay constant is pinned by
name and value, so if one drifts, building the preset fails loudly and NAMES it instead
of silently replaying a recorded game under different numbers. Only presentation
constants (colours, fonts, button layout, ...) are left unpinned, and a test fails when a
new ``config.py`` constant is neither pinned nor classified as presentation. What the pins
cannot see is a rule change in code rather than in ``config.py`` (the offer pool, the
spawn logic): the frozen fixtures ``scripts/fixtures/expert-record-v9-mm-current-1.json``
and ``-mm-current-2.json`` and the state digest catch those, with a less specific message.
A preset's own rule switches (``mm-current-2``: starting lines, locomotives and tunnels,
the line cap, no currency, the weekly locomotive) are a frozen ``Ruleset`` value in the
preset itself rather than ``config.py`` constants, so they cannot drift by tuning
``config.py``; ``test_rules_preset`` pins every one of its fields.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Mapping

import config
from maps import MapDefinition, resolve_map
from ruleset import LEGACY_RULESET, Ruleset
from station_schedule import DAY_LENGTH_STEPS

# ``config.py`` names a preset does NOT pin: presentation only (colours, fonts, button
# and HUD layout, blink animations, how passengers are drawn), plus
# ``station_unlock_milestones``, a list ``config`` itself extends at runtime (its
# generator inputs, ``station_unlock_first_increment`` / ``_increment_step``, are pinned).
CONFIG_NOT_PINNED_PATTERN = re.compile(
    r"^(save_dir_name|screen_color|station_color|station_snap_blip_.*"
    r"|station_passengers_per_row|passenger_color|passenger_display_buffer"
    r"|passenger_blink_.*|metro_color|metro_outline_.*|metro_queue_outline_.*"
    r"|metro_passengers_per_row|carriage_color|carriage_outline_.*"
    r"|carriage_queue_outline_.*|carriage_passengers_per_row|path_handle_.*"
    r"|button_.*|unlock_blink_.*|path_button_.*|fleet_button_.*"
    r"|resource_control_.*|carriage_button_.*|speed_button_.*|font_name|hud_.*"
    r"|score_.*|game_over_(font_size|hint_font_size|title_metric_spacing"
    r"|metric_spacing|content_.*|text_color|overlay_color|button_.*))$"
)
CONFIG_NOT_PINNED_NAMES = ("station_unlock_milestones",)


def comparable(value: Any) -> Any:
    """A ``config.py`` value as a pin stores it: lists as tuples, enums as their value."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return tuple(comparable(item) for item in value)
    return value


@dataclass(frozen=True)
class RulesPreset:
    name: str
    map_id: str
    map_definition_version: int
    line_geometry: str
    game_over_rule: str
    # Weekly upgrade calendar, with Interchange offers enabled (as in the VLM harness).
    weekly_offers: bool
    config_pins: Mapping[str, Any]
    # Rule switches beyond ``config.py`` (starting resources, line cap, currency, weekly
    # locomotive). A frozen value, so it cannot drift the way a config constant can;
    # ``test_rules_preset`` pins every field and the frozen fixture replays it.
    ruleset: Ruleset = LEGACY_RULESET

    def map_definition(self) -> MapDefinition:
        return resolve_map(self.map_id, self.map_definition_version)

    def assert_config_matches(self) -> None:
        """Fail loudly if a ``config.py`` constant this preset assumes has changed."""

        drifted = [
            f"{name} is {comparable(getattr(config, name, '<missing>'))!r} but {self.name} "
            f"was published with {pinned!r}"
            for name, pinned in self.config_pins.items()
            if comparable(getattr(config, name, object())) != pinned
        ]
        if drifted:
            raise ValueError(
                f"rules preset {self.name!r} no longer matches config.py: "
                + "; ".join(drifted)
                + ". A published preset is immutable so its recorded games keep "
                "replaying exactly: restore the constant, or register the changed "
                "rules as a new preset version instead of editing this one"
            )


MM_CURRENT_1 = RulesPreset(
    name="mm-current-1",
    map_id="classic",
    map_definition_version=2,
    line_geometry="octilinear",
    game_over_rule="overcrowding",
    weekly_offers=True,
    config_pins={
        "carriage_body_length": 60,
        "carriage_capacity": 6,
        "carriage_gap": 10,
        "carriage_size": 30,
        "framerate": 60,
        "game_over_rule": "overcrowding",
        "game_over_rules": ("overcrowding", "overdue_passengers"),
        "initial_num_stations": 3,
        "interchange_boarding_speed_multiplier": 4,
        "interchange_overcrowding_threshold": 18,
        "interchange_station_capacity": 36,
        "line_bend_setback": 40,
        "line_geometries": ("straight", "octilinear"),
        "line_geometry": "octilinear",
        "line_min_leg": 16,
        "max_waiting_passengers": 2,
        "metro_accel_time_ms": 1000,
        "metro_boarding_time_per_passenger_ms": 500,
        "metro_capacity": 6,
        "metro_decel_time_ms": 1000,
        "metro_size": 30,
        "metro_speed_per_ms": 0.15,
        "num_carriages": 2,
        "num_metros": 4,
        "num_paths": 4,
        "num_stations": 20,
        "OFFERS_PER_WEEK": 2,
        "overdue_passenger_threshold": 2,
        "passenger_max_wait_time_ms": 40000,
        "passenger_size": 5,
        "passenger_spawning_interval_step": 900,
        "passenger_spawning_start_step": 1,
        "path_order_shift": 10,
        "path_unlock_milestones": (0, 90, 300, 650),
        "path_width": 10,
        "screen_height": 1080,
        "screen_width": 1920,
        "station_capacity": 12,
        "station_common_shape_weights": (("2", 0.55), ("3", 0.3), ("1", 0.15)),
        "station_opening_shape_type_list": ("2", "3", "1"),
        "station_overcrowding_limit_ms": 40000,
        "station_overcrowding_threshold": 6,
        "station_shape_type_list": ("1", "2", "3", "4"),
        "station_size": 30,
        "station_special_shape_type_list": ("4", "5", "6", "7"),
        "station_special_spawn_chance": 0.2,
        "station_special_spawn_start_index": 10,
        "station_unique_shape_type_list": ("5", "6", "7"),
        "station_unique_spawn_chance": 0.35,
        "station_unique_spawn_start_index": 10,
        "station_unlock_first_increment": 10,
        "station_unlock_increment_step": 20,
        "WEEK_LENGTH_STEPS": 1200,
    },
)

# Starting resources and weekly economy: three lines, three
# locomotives and three tunnels at the start, seven lines at most, no currency (lines
# come only from the start and the weekly New Line offer), and a free locomotive every
# week plus a choice among New Line (below the cap), +1 Carriage, +2 Tunnels (maps with
# water) and Interchange. Everything else, including the pins below, is mm-current-1:
# the three overridden config values (num_paths, num_metros, path_unlock_milestones) stay
# pinned because the ruleset replaces them only for this preset, never in config.py.
# Week length, station spawning and passenger spawning are unchanged (Phase 2b).
MM_CURRENT_2 = replace(
    MM_CURRENT_1,
    name="mm-current-2",
    config_pins=dict(MM_CURRENT_1.config_pins),
    ruleset=Ruleset(
        name="mm-current-2",
        initial_lines=3,
        line_cap=7,
        path_unlock_milestones=(0,) * 7,
        initial_locomotives=3,
        tunnel_budget=3,
        currency=False,
        weekly_locomotive=True,
        new_line_only_below_cap=True,
        palette_line_colors=True,
        tunnel_offer_grant=2,
    ),
)

# London settings: mm-current-2 plus a 45 s overcrowding limit,
# 20 s days in 7-day weeks, stations opening over time by London's spawn schedule
# (map classic@3), and London's weekly offer weights, with Interchange from week 3 and
# at most two per game. Passenger spawning is unchanged.
MM_CURRENT_3 = replace(
    MM_CURRENT_2,
    name="mm-current-3",
    map_definition_version=3,
    config_pins=dict(MM_CURRENT_2.config_pins),
    ruleset=replace(
        MM_CURRENT_2.ruleset,
        name="mm-current-3",
        week_length_steps=7 * DAY_LENGTH_STEPS,
        overcrowding_limit_ms=45_000,
        offer_weights=(
            ("new_line", 1.0),
            ("tunnel", 0.4),
            ("carriage", 1.0),
            ("interchange", 0.5),
        ),
        interchange_first_week=3,
        interchange_max=2,
    ),
)

# mm-current-3 with a 128-station cap
# instead of config's 20, on map classic@4, which keeps
# stations at least 80 px apart so 128 fit this fixed screen without overlapping.
MM_CURRENT_4 = replace(
    MM_CURRENT_3,
    name="mm-current-4",
    map_definition_version=4,
    config_pins=dict(MM_CURRENT_3.config_pins),
    ruleset=replace(MM_CURRENT_3.ruleset, name="mm-current-4", station_cap=128),
)

# Newest last. Add a new version here; never edit a published one.
MM_CURRENT_5 = replace(
    MM_CURRENT_4,
    name="mm-current-5",
    config_pins=dict(MM_CURRENT_4.config_pins),
    ruleset=replace(
        MM_CURRENT_4.ruleset,
        name="mm-current-5",
        passenger_spawn_intervals=(("2", 600), ("3", 1200), ("1", 800)),
    ),
)

MM_CURRENT_6 = replace(
    MM_CURRENT_5,
    name="mm-current-6",
    map_id="london-waterless",
    map_definition_version=1,
    config_pins=dict(MM_CURRENT_5.config_pins),
    ruleset=replace(
        MM_CURRENT_5.ruleset,
        name="mm-current-6",
        passenger_spawn_intervals=(),
        london_spawning=True,
        initial_carriages=0,
        max_locomotives_per_line=4,
    ),
)

# London from data/cities/london.json: the Thames, three starting
# crossings plus the weekly Tunnels offer, and stations on the city grids.
MM_CURRENT_7 = replace(
    MM_CURRENT_6,
    name="mm-current-7",
    map_id="london",
    map_definition_version=1,
    config_pins=dict(MM_CURRENT_6.config_pins),
    ruleset=replace(
        MM_CURRENT_6.ruleset,
        name="mm-current-7",
        train_relocation=True,
        original_overcrowding=True,
        sharp_turn_stops=True,
        held_line_removal=True,
        train_headway=True,
        carriage_moves=True,
    ),
)

# mm-current-7 with circular bends (original_bend.py): corners of
# radius 20 with concentric lanes, and no hop straightened for a short leg.
MM_CURRENT_8 = replace(
    MM_CURRENT_7,
    name="mm-current-8",
    line_geometry="original",
    config_pins=dict(MM_CURRENT_7.config_pins),
    ruleset=replace(MM_CURRENT_7.ruleset, name="mm-current-8"),
)

# mm-current-8 with train and carriage dragging (drop_points.py): drops
# on a point of a line, pickup of any train, nearest-train carriages, and no way back to
# the toolbar.
MM_CURRENT_9 = replace(
    MM_CURRENT_8,
    name="mm-current-9",
    config_pins=dict(MM_CURRENT_8.config_pins),
    ruleset=replace(MM_CURRENT_8.ruleset, name="mm-current-9", drop_points=True),
)

# mm-current-9 with ranked selection of which leg of a bend comes first
# (bend_order.py): ranked by tunnel, line crossings and direction, not leftmost-axis.
MM_CURRENT_10 = replace(
    MM_CURRENT_9,
    name="mm-current-10",
    line_geometry="original-routed",
    config_pins=dict(MM_CURRENT_9.config_pins),
    ruleset=replace(MM_CURRENT_9.ruleset, name="mm-current-10"),
)

# mm-current-10 with two more rules: trains slow to 0.4 of their speed where
# another line crosses theirs (crossing_slowdown.py), and the weekly draw can force a
# Tunnel offer when tunnels run low (weekly_offers.forced_tunnel_chance).
MM_CURRENT_11 = replace(
    MM_CURRENT_10,
    name="mm-current-11",
    config_pins=dict(MM_CURRENT_10.config_pins),
    ruleset=replace(
        MM_CURRENT_10.ruleset,
        name="mm-current-11",
        line_crossing_slowdown=True,
        forced_tunnel_offer=True,
    ),
)

# mm-current-11 with passenger routing (time_routing.py): fastest route by
# estimated time over specific trains, re-searched at every stop.
MM_CURRENT_12 = replace(
    MM_CURRENT_11,
    name="mm-current-12",
    config_pins=dict(MM_CURRENT_11.config_pins),
    ruleset=replace(MM_CURRENT_11.ruleset, name="mm-current-12", time_routing=True),
)

# mm-current-12 where a new line gets a free train at once (ruleset.auto_assign_on_create),
# with everything else, replay-visible or not, unchanged from mm-current-12.
# MM_CURRENT_13 below keeps the earlier preset name loadable.
MINI_METRO_ENV = replace(
    MM_CURRENT_12,
    name="mini-metro-env",
    config_pins=dict(MM_CURRENT_12.config_pins),
    ruleset=replace(
        MM_CURRENT_12.ruleset, name="mini-metro-env", auto_assign_on_create=True
    ),
)
# The same rules under their old name, for records made before the rename: a record
# stores its preset name and its state digests hash the ruleset name, so replaying one
# needs both names unchanged. Resolvable, but not listed for new games.
MM_CURRENT_13 = replace(
    MINI_METRO_ENV,
    name="mm-current-13",
    config_pins=dict(MINI_METRO_ENV.config_pins),
    ruleset=replace(MINI_METRO_ENV.ruleset, name="mm-current-13"),
)

RULES_PRESETS: dict[str, RulesPreset] = {
    preset.name: preset
    for preset in (
        MM_CURRENT_1,
        MM_CURRENT_2,
        MM_CURRENT_3,
        MM_CURRENT_4,
        MM_CURRENT_5,
        MM_CURRENT_6,
        MM_CURRENT_7,
        MM_CURRENT_8,
        MM_CURRENT_9,
        MM_CURRENT_10,
        MM_CURRENT_11,
        MM_CURRENT_12,
        MINI_METRO_ENV,
    )
}
LEGACY_RULES_PRESETS: dict[str, RulesPreset] = {MM_CURRENT_13.name: MM_CURRENT_13}
# The preset new expert games use. mm-current-7 to mini-metro-env are registered but not
# current until their simulator, C simulator and policy inputs are validated.
CURRENT_RULES_PRESET = "mm-current-6"
# The default preset for VLM players, independently of the default for expert games
# and training.
VLM_RULES_PRESET = "mm-current-10"


def resolve_rules_preset(name: object) -> RulesPreset:
    """Return the preset called ``name``, or raise listing the valid names."""

    presets = {**RULES_PRESETS, **LEGACY_RULES_PRESETS}
    preset = presets.get(name) if isinstance(name, str) else None
    if preset is None:
        raise ValueError(
            f"unknown rules preset {name!r}; valid presets: "
            f"{', '.join(RULES_PRESETS)} (current: {CURRENT_RULES_PRESET})"
        )
    return preset
