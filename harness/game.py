"""A recorded game and its turn clock: the part every player (agent tools, the policy) shares."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from env import MiniMetroEnv
from game_clock import FixedStepClock
from harness.records.recorder import RecordingEnv
from maps import map_by_id
from rules_presets import VLM_RULES_PRESET, resolve_rules_preset

DEFAULT_TURN_MS = 5_000
# Spawning counts simulation steps (60 per game second) while passenger waits count
# milliseconds, so time must advance in the game's own 60 Hz steps, never coarser.
_STEP_PATTERN_MS = FixedStepClock.STEP_PATTERN_MS


def new_env(
    seed: int,
    map_id: str | None,
    *,
    weekly_offers: bool = True,
    meta: dict[str, Any] | None = None,
    rules_preset: str = VLM_RULES_PRESET,
) -> Any:
    # The VLM plays the canonical rules preset (octilinear lines, overcrowding game
    # over, the weekly upgrade calendar with Interchange: the model is shown each
    # week's offers and picks one with choose_offer, and the simulation stays frozen
    # until it does). Every step goes through the recorder, so the run yields a
    # lossless v9 expert record any other driver would produce identically.
    map_definition = _named_map(map_id, rules_preset) if map_id is not None else None
    if not weekly_offers:
        # Not a preset game and not recordable: only for regression tests that
        # replay runs made before the weekly calendar existed.
        legacy = MiniMetroEnv(weekly_offers=False, line_geometry="octilinear")
        legacy.reset(seed=seed, map_definition=map_definition)
        return legacy
    env = RecordingEnv(MiniMetroEnv(rules_preset=rules_preset), meta=meta)
    env.reset(seed=seed, map_definition=map_definition)
    return env


def _named_map(map_id: str, rules_preset: str) -> Any:
    # Naming the preset's own map keeps the preset's version (mm-current-3: classic@3,
    # with London's station schedule) instead of the newest saveable one.
    preset = resolve_rules_preset(rules_preset)
    if map_id == preset.map_id:
        return preset.map_definition()
    return map_by_id(map_id)


@dataclass
class TurnClock:
    """60 Hz step cadence carried across turns: only whole steps run, and time a
    turn could not spend on a whole step carries into the next turn."""

    step_index: int = 0
    carry_ms: int = 0


def advance_turn(
    env: MiniMetroEnv, turn_ms: int, clock: TurnClock | None = None
) -> dict[str, Any]:
    """Run game time for up to ``turn_ms``, stopping early at game over or when a
    new station appears (the model should get to react to it)."""

    clock = clock if clock is not None else TurnClock()
    station_count = len(env.mediator.stations)
    budget = clock.carry_ms + turn_ms
    while not env.mediator.is_game_over:
        if env.mediator.is_week_boundary_pending:
            # A held week boundary ends the turn (the model must choose); like a new
            # station, it forfeits any sub-step time still owed.
            budget = 0
            break
        step_ms = _STEP_PATTERN_MS[clock.step_index % len(_STEP_PATTERN_MS)]
        if step_ms > budget:
            break
        # Idle ticks skip the observation nobody reads; the turn builds one at the end.
        env.step_noop(step_ms)
        clock.step_index += 1
        budget -= step_ms
        if len(env.mediator.stations) != station_count:
            budget = 0  # the turn ends here; unspent time is not owed later
            break
    clock.carry_ms = budget if not env.mediator.is_game_over else 0
    return env.observe()
