from typing import Any, Dict, Tuple

import numpy as np

import drop_points
from action_rejection import explain_rejection
from env_observation_extras import (
    extra_arrays,
    geometry_block,
    line_credits_block,
    line_limits_block,
    overcrowding_ms_array,
    path_geometry_fields,
    station_weekly_fields,
    weekly_block,
)
from line_geometry import validate_geometry
from maps import CLASSIC_V1, MapDefinition
from mediator import Mediator
from rules_presets import RulesPreset, resolve_rules_preset
from ruleset import LEGACY_RULESET

DELIVERIES_REWARD_MODE = "deliveries"
LINE_CREDITS_DELTA_REWARD_MODE = "line_credits_delta"
_REWARD_MODES = (DELIVERIES_REWARD_MODE, LINE_CREDITS_DELTA_REWARD_MODE)
_GAME_OVER = "the game is over; no further actions are accepted"


class MiniMetroEnv:
    def __init__(
        self,
        dt_ms: int | None = None,
        *,
        reward_mode: str = DELIVERIES_REWARD_MODE,
        weekly_offers: bool | None = None,
        line_geometry: str | None = None,
        map_definition: MapDefinition | None = None,
        rules_preset: str | None = None,
    ) -> None:
        """``weekly_offers=True`` opts in to the weekly upgrade calendar.

        Default False keeps every existing env user byte-identical. When True, each
        week (``Mediator.week_length_steps``: ``WEEK_LENGTH_STEPS`` unless the rules
        preset sets its own) of simulation steps the game HOLDS at a week boundary with
        ``OFFERS_PER_WEEK`` offers pending: ``step()`` keeps accepting actions but the
        simulation does not advance (no time, no reward, no game over) until a
        ``{"type": "choose_offer", "offer_index": i}`` action resolves the boundary; the
        observation's ``structured["weekly"]`` block and ``info["offer_pending"]`` say so.
        An Interchange offer banks into an inventory that
        ``{"type": "place_interchange", "station_index": s}`` spends.

        ``line_geometry`` defaults to ``"straight"``, not the game's default
        ``"octilinear"``: like ``CLASSIC_V1`` below, the environment's seeded
        scenarios, recorded replays and baselines were all made on straight
        lines. Pass ``"octilinear"`` to play with rounded 0/45/90-degree routing.

        ``map_definition`` is the map every ``reset()`` builds unless that call names
        another; it defaults to ``CLASSIC_V1`` (see ``reset``).

        ``rules_preset`` names a versioned bundle of the current rules (see
        ``rules_presets``; ``"mm-current-1"``: classic map v2, octilinear lines, the
        overcrowding game-over rule, weekly offers with Interchange; ``"mm-current-2"``
        adds starting resources, a 7-line cap, no credits). The preset owns
        ``weekly_offers`` and ``line_geometry``: passing a value that contradicts it
        raises. ``map_definition`` may still override the preset's map; expert records
        store whichever map was played. The default, ``None``, changes nothing.
        """

        preset: RulesPreset | None = None
        if rules_preset is not None:
            preset = resolve_rules_preset(rules_preset)
            preset.assert_config_matches()
            for option, given, fixed in (
                ("weekly_offers", weekly_offers, preset.weekly_offers),
                ("line_geometry", line_geometry, preset.line_geometry),
            ):
                if given is not None and given != fixed:
                    raise ValueError(
                        f"{option}={given!r} contradicts rules_preset "
                        f"{preset.name!r}, which fixes {option}={fixed!r}; drop "
                        f"{option}= to play the preset, or drop rules_preset= to "
                        "choose the rules by hand"
                    )
            weekly_offers, line_geometry = preset.weekly_offers, preset.line_geometry
            if map_definition is None:
                map_definition = preset.map_definition()
        self.rules_preset = preset
        self.ruleset = LEGACY_RULESET if preset is None else preset.ruleset
        self.dt_ms_default = dt_ms
        self.reward_mode = reward_mode
        self.weekly_offers = bool(weekly_offers)
        self.line_geometry = validate_geometry(
            "straight" if line_geometry is None else line_geometry
        )
        if self.line_geometry == "original-routed" and preset is None:
            raise ValueError(
                "line_geometry='original-routed' is only played under its rules "
                "preset (mm-current-10): pass rules_preset='mm-current-10' instead"
            )
        self.map_definition = (
            map_definition if map_definition is not None else CLASSIC_V1
        )
        self.mediator = self._configured(
            Mediator(map_definition=self.map_definition, ruleset=self.ruleset)
        )
        self.last_deliveries = self.mediator.deliveries
        self.last_line_credits = self.mediator.line_credits

    def _configured(self, mediator: Mediator) -> Mediator:
        mediator.line_geometry = self.line_geometry
        if self.rules_preset is not None:
            mediator.game_over_rule = self.rules_preset.game_over_rule
        if self.weekly_offers:
            mediator.week_calendar = True
            mediator.interchange_offers_enabled = True
        return mediator

    @property
    def reward_mode(self) -> str:
        return self._reward_mode

    @reward_mode.setter
    def reward_mode(self, value: str) -> None:
        if value not in _REWARD_MODES:
            choices = ", ".join(_REWARD_MODES)
            raise ValueError(f"reward_mode must be one of: {choices}")
        self.ruleset.check_reward_mode(value)
        self._reward_mode = value

    @property
    def last_score(self) -> int:
        """Deprecated writable alias for the line-credit reward baseline."""

        return self.last_line_credits

    @last_score.setter
    def last_score(self, value: int) -> None:
        self.last_line_credits = value

    def reset(
        self,
        seed: int | None = None,
        *,
        map_definition: MapDefinition | None = None,
    ) -> Dict[str, Any]:
        """Start a new game on ``map_definition``.

        The default is the constructor's map, itself ``CLASSIC_V1`` (uniform station
        shapes) unless a ``rules_preset`` or ``map_definition=`` chose another, not the
        current classic map: seeded scenarios, RL baselines and recorded replays reset
        through this method and must keep drawing the stations they were built
        on. Pass ``maps.CLASSIC`` (or another current map) for weighted shape odds.
        """

        retired: list[Any] = []
        seen: set[int] = set()
        old_mediator = getattr(self, "mediator", None)
        old_metros = list(getattr(old_mediator, "metros", ()))
        for path in getattr(old_mediator, "paths", ()):
            old_metros.extend(getattr(path, "metros", ()))
        for metro in old_metros:
            if id(metro) in seen:
                continue
            seen.add(id(metro))
            retired.append(metro)
        for metro in retired:
            metro._station_service_action = None
            metro.stop_time_remaining_ms = 0
            metro.boarding_progress_ms = 0
        self.mediator = self._configured(
            Mediator(
                seed=seed,
                ruleset=self.ruleset,
                map_definition=(
                    map_definition
                    if map_definition is not None
                    else self.map_definition
                ),
            )
        )
        self.last_deliveries = self.mediator.deliveries
        self.last_line_credits = self.mediator.line_credits
        return self.observe()

    def _reward_delta(self) -> int:
        deliveries_delta = self.mediator.deliveries - self.last_deliveries
        line_credits_delta = self.mediator.line_credits - self.last_line_credits
        self.last_deliveries = self.mediator.deliveries
        self.last_line_credits = self.mediator.line_credits
        if self.reward_mode == DELIVERIES_REWARD_MODE:
            return deliveries_delta
        if self.reward_mode == LINE_CREDITS_DELTA_REWARD_MODE:
            return line_credits_delta
        raise RuntimeError(f"unsupported reward mode: {self.reward_mode!r}")

    def step(
        self, action: Dict[str, Any] | None = None, dt_ms: int | None = None
    ) -> Tuple[Dict[str, Any], int, bool, Dict[str, Any]]:
        if self.mediator.is_game_over:
            obs = self.observe()
            reward = self._reward_delta()
            info = {"action_ok": False, "rejection": _GAME_OVER}
            if self.weekly_offers:
                info["offer_pending"] = False  # a finished game holds no boundary
            return obs, reward, True, info

        if action is None:
            action = {"type": "noop"}
        action_ok = self.mediator.apply_action(action)
        # A rejected action never mutates state, so explain it before any time step.
        rejection = None if action_ok else explain_rejection(self.mediator, action)
        obs, reward, done, info = self._complete_step(action_ok, dt_ms)
        if rejection is not None:
            info["rejection"] = rejection
        return obs, reward, done, info

    def step_legacy_auto_assignment(
        self, action: Dict[str, Any] | None = None, dt_ms: int | None = None
    ) -> Tuple[Dict[str, Any], int, bool, Dict[str, Any]]:
        """Reproduce the pre-explicit-fleet create-and-assign transition."""

        if self.mediator.is_game_over:
            return self.step(action, dt_ms=dt_ms)
        if type(action) is not dict or action.get("type") != "create_path":
            return self.step(action, dt_ms=dt_ms)

        had_capacity = len(self.mediator.metros) < self.mediator.num_metros
        existing_paths = tuple(self.mediator.paths)
        action_ok = self.mediator.apply_action(action)
        if action_ok and had_capacity:
            new_paths = [
                path
                for path in self.mediator.paths
                if all(path is not existing for existing in existing_paths)
            ]
            if len(new_paths) != 1:
                raise RuntimeError(
                    "legacy create_path did not append exactly one active path"
                )
            if not self.mediator.assign_locomotive(new_paths[0]):
                raise RuntimeError("legacy create_path locomotive assignment failed")

        rejection = None if action_ok else explain_rejection(self.mediator, action)
        obs, reward, done, info = self._complete_step(action_ok, dt_ms)
        if rejection is not None:
            info["rejection"] = rejection
        return obs, reward, done, info

    def step_noop(self, dt_ms: int | None = None) -> Tuple[int, bool, Dict[str, Any]]:
        """``step({"type": "noop"}, dt_ms)`` without building the observation.

        Same transition, reward, done flag and info; only the discarded
        observation is skipped, so a driver running many idle ticks can call
        ``observe()`` once afterwards. After game over this is ``step`` itself.
        The one observation conversion a valid game can make fail (the int64
        overcrowding timers) still runs, so it raises where ``step`` would; a
        state corrupted outside the game raises at the next ``observe()``.
        """

        if self.mediator.is_game_over:
            _, reward, done, info = self.step({"type": "noop"}, dt_ms=dt_ms)
            return reward, done, info
        action = {"type": "noop"}
        action_ok = self.mediator.apply_action(action)
        rejection = None if action_ok else explain_rejection(self.mediator, action)
        _, reward, done, info = self._complete_step(action_ok, dt_ms, observe=False)
        if rejection is not None:
            info["rejection"] = rejection
        return reward, done, info

    def _complete_step(
        self, action_ok: bool, dt_ms: int | None, *, observe: bool = True
    ) -> Tuple[Dict[str, Any], int, bool, Dict[str, Any]]:
        if dt_ms is None:
            dt_ms = self.dt_ms_default
        if action_ok and dt_ms is not None:
            self.mediator.step_time(dt_ms)

        if observe:
            obs = self.observe()
        else:
            obs = {}
            if self._has_extra_arrays():
                overcrowding_ms_array(self.mediator.stations)
        reward = self._reward_delta()
        done = self.mediator.is_game_over
        info = {"action_ok": action_ok}
        if self.weekly_offers:
            info["offer_pending"] = self.mediator.is_week_boundary_pending
        return obs, reward, done, info

    def observe(self) -> Dict[str, Any]:
        station_id_to_index = {
            station.id: idx for idx, station in enumerate(self.mediator.stations)
        }
        path_id_to_index = {
            path.id: idx for idx, path in enumerate(self.mediator.paths)
        }
        metro_id_to_index = {
            metro.id: idx for idx, metro in enumerate(self.mediator.metros)
        }
        passenger_id_to_index = {
            passenger.id: idx for idx, passenger in enumerate(self.mediator.passengers)
        }
        metro_queue_states: Dict[int, bool] = {}
        for metro in self.mediator.metros:
            queue_state = getattr(metro, "is_unassignment_queued", None)
            if type(queue_state) is not bool:
                raise ValueError("metro unassignment queue state must be boolean")
            metro_queue_states[id(metro)] = queue_state

        passenger_locations: Dict[str, Tuple[str, str] | None] = {
            passenger.id: None for passenger in self.mediator.passengers
        }
        for station in self.mediator.stations:
            for passenger in station.passengers:
                passenger_locations[passenger.id] = ("station", station.id)
        for metro in self.mediator.metros:
            for passenger in metro.passengers:
                passenger_locations[passenger.id] = ("metro", metro.id)

        structured = {
            "stations": [
                {
                    "id": station.id,
                    "position": (station.position.left, station.position.top),
                    "shape_type": station.shape.type,
                    "passenger_ids": [p.id for p in station.passengers],
                    "passenger_count": len(station.passengers),
                    "overcrowding_ms": station.overcrowding_ms,
                    **station_weekly_fields(self.mediator, station, self.weekly_offers),
                }
                for station in self.mediator.stations
            ],
            "overcrowding": {
                "rule": self.mediator.game_over_rule,
                "threshold": self.mediator.station_overcrowding_threshold,
                "limit_ms": self.mediator.station_overcrowding_limit_ms,
            },
            "paths": [
                {
                    "id": path.id,
                    "station_ids": [s.id for s in path.stations],
                    "is_looped": path.is_looped,
                    "color": path.color,
                    **path_geometry_fields(self.mediator, path),
                    # Trains in move_locomotive's train_index order, when drops exist.
                    **(
                        {"metro_ids": [m.id for m in path.metros]}
                        if drop_points.enabled(self.mediator)
                        else {}
                    ),
                }
                for path in self.mediator.paths
            ],
            "metros": [
                {
                    "id": metro.id,
                    "path_id": metro.path_id,
                    "position": (
                        (metro.position.left, metro.position.top)
                        if metro.position is not None
                        else None
                    ),
                    "current_station_id": (
                        metro.current_station.id if metro.current_station else None
                    ),
                    "passenger_ids": [p.id for p in metro.passengers],
                    "unassignment_queued": metro_queue_states[id(metro)],
                    "capacity": metro.capacity,
                    "carriage_ids": [carriage.id for carriage in metro.carriages],
                }
                for metro in self.mediator.metros
            ],
            "carriages": [
                {
                    "id": carriage.id,
                    "capacity": carriage.capacity,
                    "metro_id": metro.id,
                    "attachment_index": attachment_index,
                }
                for metro in self.mediator.metros
                for attachment_index, carriage in enumerate(metro.carriages)
            ],
            "passengers": [
                {
                    "id": passenger.id,
                    "destination_shape_type": passenger.destination_shape.type,
                    "is_at_destination": passenger.is_at_destination,
                    "location": passenger_locations[passenger.id],
                }
                for passenger in self.mediator.passengers
            ],
            "fleet": {
                "locomotives_total": self.mediator.num_metros,
                "locomotives_assigned": len(self.mediator.metros),
                "locomotives_available": self.mediator.available_locomotives,
                "locomotives_queued": sum(metro_queue_states.values()),
                "carriages_total": self.mediator.num_carriages,
                "carriages_assigned": self.mediator.assigned_carriages,
                "carriages_available": self.mediator.available_carriages,
            },
            # GM-09c: a SIBLING of "fleet" (never inside it), so the checkpoint's
            # exact fleet-key whitelist is untouched and _normalize_observation
            # ignores this block; None on an unbounded map (CLASSIC).
            "tunnels": {
                "total": self.mediator.num_tunnels,
                "consumed": self.mediator.consumed_tunnels,
                "available": self.mediator.available_tunnels,
            },
            "deliveries": self.mediator.deliveries,
            **line_credits_block(self.mediator),
            **line_limits_block(self.mediator, self.rules_preset is not None),
            "score": self.mediator.score,
            "time_ms": self.mediator.time_ms,
            "steps": self.mediator.steps,
            "is_paused": self.mediator.is_paused,
            "is_game_over": self.mediator.is_game_over,
            **geometry_block(self.mediator),
            **weekly_block(self.mediator, self.weekly_offers),
            "index": {
                "station_id_to_index": station_id_to_index,
                "path_id_to_index": path_id_to_index,
                "metro_id_to_index": metro_id_to_index,
                "passenger_id_to_index": passenger_id_to_index,
            },
        }

        arrays = self._encode_numpy(
            station_id_to_index,
            path_id_to_index,
            metro_id_to_index,
            passenger_id_to_index,
        )

        return {"structured": structured, "arrays": arrays}

    def _encode_numpy(
        self,
        station_id_to_index: Dict[str, int],
        path_id_to_index: Dict[str, int],
        metro_id_to_index: Dict[str, int],
        passenger_id_to_index: Dict[str, int],
    ) -> Dict[str, Any]:
        station_positions = np.array(
            [
                [station.position.left, station.position.top]
                for station in self.mediator.stations
            ],
            dtype=np.float32,
        )
        station_shape_types = np.array(
            [int(station.shape.type.value) for station in self.mediator.stations],
            dtype=np.int64,
        )
        station_passenger_counts = np.array(
            [len(station.passengers) for station in self.mediator.stations],
            dtype=np.int64,
        )
        path_station_indices = [
            np.array([station_id_to_index[s.id] for s in path.stations], dtype=np.int64)
            for path in self.mediator.paths
        ]
        path_is_looped = np.array(
            [int(path.is_looped) for path in self.mediator.paths], dtype=np.int64
        )

        metro_positions_list = [
            [metro.position.left, metro.position.top]
            if metro.position is not None
            else [-1, -1]
            for metro in self.mediator.metros
        ]
        if metro_positions_list:
            metro_positions = np.array(metro_positions_list, dtype=np.float32)
        else:
            metro_positions = np.zeros((0, 2), dtype=np.float32)
        metro_path_indices = np.array(
            [path_id_to_index.get(metro.path_id, -1) for metro in self.mediator.metros],
            dtype=np.int64,
        )

        passenger_destination_types = np.array(
            [
                int(passenger.destination_shape.type.value)
                for passenger in self.mediator.passengers
            ],
            dtype=np.int64,
        )
        passenger_station_indices = np.full(
            (len(self.mediator.passengers),), -1, dtype=np.int64
        )
        passenger_metro_indices = np.full(
            (len(self.mediator.passengers),), -1, dtype=np.int64
        )

        for station in self.mediator.stations:
            for passenger in station.passengers:
                idx = passenger_id_to_index.get(passenger.id)
                if idx is not None:
                    passenger_station_indices[idx] = station_id_to_index[station.id]
        for metro in self.mediator.metros:
            for passenger in metro.passengers:
                idx = passenger_id_to_index.get(passenger.id)
                if idx is not None:
                    passenger_metro_indices[idx] = metro_id_to_index[metro.id]

        arrays = {
            "station_positions": station_positions,
            "station_shape_types": station_shape_types,
            "station_passenger_counts": station_passenger_counts,
            "path_station_indices": path_station_indices,
            "path_is_looped": path_is_looped,
            "metro_positions": metro_positions,
            "metro_path_indices": metro_path_indices,
            "passenger_destination_types": passenger_destination_types,
            "passenger_station_indices": passenger_station_indices,
            "passenger_metro_indices": passenger_metro_indices,
        }
        arrays.update(
            extra_arrays(
                self.mediator,
                extended=self._has_extra_arrays(),
                weekly_offers=self.weekly_offers,
            )
        )
        return arrays

    def _has_extra_arrays(self) -> bool:
        return self.weekly_offers or self.rules_preset is not None


def legacy_auto_assignment_step(
    env: MiniMetroEnv,
    action: Dict[str, Any] | None = None,
    dt_ms: int | None = None,
) -> Tuple[Dict[str, Any], int, bool, Dict[str, Any]]:
    """Run one historical transition without duplicating driver-side semantics."""

    if type(action) is dict and action.get("type") == "create_path":
        method = getattr(env, "step_legacy_auto_assignment", None)
        if method is None:
            raise ValueError(
                "legacy create_path replay requires explicit assignment support"
            )
        return method(action, dt_ms=dt_ms)
    return env.step(action, dt_ms=dt_ms)
