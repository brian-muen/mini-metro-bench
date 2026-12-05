"""The rule switches a ``Mediator`` can run under, beyond the ``config.py`` constants.

``config.py`` holds the legacy rules (one starting line, four locomotives, a four-line cap
bought with line credits, a locomotive among the weekly offers). A rules preset that
changes those rules (``mm-current-2``) hands the ``Mediator`` a :class:`Ruleset` instead;
the default :data:`LEGACY_RULESET` leaves every field at "use ``config.py``", so a game
built without one is byte-identical to what it always was.

Stdlib-only, so the mediator, progression, offers and the preset registry can all import
it without a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable


@dataclass(frozen=True)
class Ruleset:
    """Immutable rule values; ``None`` means "keep the ``config.py`` value"."""

    name: str = "legacy"
    # Lines unlocked at the start (legacy: 1).
    initial_lines: int = 1
    # Most lines that can ever be unlocked (legacy: ``config.num_paths``).
    line_cap: int | None = None
    # Per-line unlock milestones the progression sizes its price table from (legacy:
    # ``config.path_unlock_milestones``). Without a currency they are never charged, so a
    # currency-free ruleset sets one zero per line, which keeps every save-schema
    # invariant (one milestone per line, prices = differences) true.
    path_unlock_milestones: tuple[int, ...] | None = None
    # Locomotives owned at the start (legacy: ``config.num_metros``).
    initial_locomotives: int | None = None
    initial_carriages: int | None = None
    max_locomotives_per_line: int | None = None
    # Tunnels on a map WITH water (legacy: the map's own budget); maps without water
    # stay unbounded either way.
    tunnel_budget: int | None = None
    # False: no line credits, ``buy_line`` is refused, and the score is the deliveries.
    currency: bool = True
    # True: every week boundary grants +1 locomotive before the offers, and the
    # locomotive is not one of them.
    weekly_locomotive: bool = False
    # True: the New Line offer is left out of the pool once every line is unlocked
    # (legacy: it stays in the pool and is then a no-op).
    new_line_only_below_cap: bool = False
    # True: each line's colour sits at a distinct display-palette hue (line_palette.py)
    # instead of a random hue, so up to seven lines never share a drawn colour.
    palette_line_colors: bool = False
    # True: station overcrowding timer (overcrowding_original.py): 2 s grace
    # after the ring fills, frozen while a train stops, 5 s after each weekly
    # choice, and game over checked once per in-game hour.
    original_overcrowding: bool = False
    # True: ``move_locomotive`` drags a running train to a station of any line
    # (train_relocation.py).
    train_relocation: bool = False
    # True: trains always stop at line ends and sharp turns (turn_stops.py);
    # False: a train stops only to serve someone.
    sharp_turn_stops: bool = False
    # True: a removed line's running trains finish their run to the next station
    # and unload there before returning (held_trains.py).
    held_line_removal: bool = False
    # True: a train at rest at a station waits while the train ahead is closer
    # than 0.8 x line length / train count (headway.py).
    train_headway: bool = False
    # True: ``move_carriage`` drags a carriage between trains (carriage_moves.py),
    # handed over at the source train's next station.
    carriage_moves: bool = False
    # True: trains and carriages are dropped on a point of a line, any train can be
    # picked up, and nothing goes back to the toolbar (drop_points.py).
    drop_points: bool = False
    # True: a train's target speed is 0.4 of its top speed where another line crosses
    # its own (crossing_slowdown.py).
    line_crossing_slowdown: bool = False
    # True: before the weighted weekly draw, a Tunnel offer is forced in with a chance
    # set by the tunnels left (0.4 with one, 0.7 with none).
    forced_tunnel_offer: bool = False
    # True: passengers route by estimated time and board only the train their fastest
    # route starts with; riders get off where it stops continuing (time_routing.py).
    time_routing: bool = False
    # True: ``create_path`` also assigns a free locomotive to the new line when the
    # line has room for one (mini-metro-env). The assignment is
    # part of the creation, not a second recorded action; ``replace_path`` adds none.
    auto_assign_on_create: bool = False
    # Tunnels one weekly Tunnel offer grants (legacy: 1).
    tunnel_offer_grant: int = 1
    # Steps per weekly calendar week (legacy: ``config.WEEK_LENGTH_STEPS``).
    week_length_steps: int | None = None
    # Overcrowding time limit in ms (legacy: ``config.station_overcrowding_limit_ms``).
    overcrowding_limit_ms: int | None = None
    # Relative weights of the weekly offer kinds, as (kind value, weight) pairs; None
    # draws them equally likely (legacy).
    offer_weights: tuple[tuple[str, float], ...] | None = None
    # The first week (numbered from 1, as the game shows it) whose starting boundary may
    # offer an Interchange (legacy: any week), and the most Interchanges a game can win,
    # banked or placed (legacy: no cap).
    interchange_first_week: int = 0
    interchange_max: int | None = None
    # Most stations a game can open on a map with a station schedule (legacy:
    # ``config.num_stations``, 20). Maps without one open stations by delivery
    # milestones, which stop at 20, so they keep 20 whatever this says.
    station_cap: int | None = None
    # Fixed base intervals in 60 Hz simulation steps, keyed by ShapeType.value.
    # Unlisted shapes retain the legacy random interval. These are weekday base
    # averages, not hourly schedules or demand multipliers.
    passenger_spawn_intervals: tuple[tuple[str, int], ...] = ()

    # Versioned London daily schedules; old presets keep interval spawning.
    london_spawning: bool = False

    def __post_init__(self) -> None:
        if self.initial_carriages is not None and (
            type(self.initial_carriages) is not int or self.initial_carriages < 0
        ):
            raise ValueError(
                f"ruleset {self.name!r}: initial_carriages is {self.initial_carriages!r}; give a nonnegative integer or None"
            )
        if type(self.london_spawning) is not bool:
            raise ValueError(
                f"ruleset {self.name!r}: london_spawning must be a bool; got {self.london_spawning!r}"
            )
        intervals = self.passenger_spawn_intervals
        if (
            not isinstance(intervals, tuple)
            or any(
                not isinstance(pair, tuple)
                or len(pair) != 2
                or pair[0] not in tuple(str(i) for i in range(1, 8))
                or type(pair[1]) is not int
                or pair[1] < 1
                for pair in intervals
            )
            or len({pair[0] for pair in intervals}) != len(intervals)
        ):
            raise ValueError(
                f"ruleset {self.name!r}: passenger_spawn_intervals is {intervals!r}; "
                "give a tuple of (shape value '1' through '7', positive whole step "
                "count) tuples with unique shapes"
            )
        cap = self.line_cap
        if self.path_unlock_milestones is not None and len(
            self.path_unlock_milestones
        ) != (cap or len(self.path_unlock_milestones)):
            raise ValueError(
                f"ruleset {self.name!r}: path_unlock_milestones has "
                f"{len(self.path_unlock_milestones)} entries but line_cap is {cap}; "
                "give exactly one milestone per line"
            )
        self._validate_weekly_fields()
        if cap is not None and not 1 <= self.initial_lines <= cap:
            raise ValueError(
                f"ruleset {self.name!r}: initial_lines {self.initial_lines} must be "
                f"between 1 and line_cap {cap}"
            )

    def _validate_weekly_fields(self) -> None:
        where = f"ruleset {self.name!r}"
        for field in (
            "week_length_steps",
            "overcrowding_limit_ms",
            "interchange_max",
            "station_cap",
            "max_locomotives_per_line",
        ):
            value = getattr(self, field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(
                    f"{where}: {field} is {value!r}; give a positive whole number, or "
                    "None to keep the legacy value"
                )
        if self.offer_weights is None:
            return
        known = {"new_line", "locomotive", "carriage", "tunnel", "interchange"}
        names = [name for name, _weight in self.offer_weights]
        if len(set(names)) != len(names):
            raise ValueError(f"{where}: offer_weights names a kind twice: {names}")
        for name, weight in self.offer_weights:
            if name not in known:
                raise ValueError(
                    f"{where}: offer_weights has unknown kind {name!r}; known kinds: "
                    f"{sorted(known)}"
                )
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not 0 < weight < float("inf")
            ):
                raise ValueError(
                    f"{where}: offer weight for {name!r} is {weight!r}; give a "
                    "positive finite number"
                )

    def starting_carriages(self, default: int) -> int:
        return default if self.initial_carriages is None else self.initial_carriages

    def layout_validator(self, validator: Callable[..., None]) -> Callable[..., None]:
        """``validator`` (the resource-control layout check) sized for this line cap."""

        if self.line_cap is None:
            return validator
        return partial(validator, path_count=self.line_cap)

    def check_reward_mode(self, mode: str) -> None:
        """Refuse a reward mode this ruleset cannot pay out."""

        if mode == "line_credits_delta" and not self.currency:
            raise ValueError(
                f"reward_mode {mode!r} pays the change in line credits, and the "
                f"{self.name} rules have no line credits (it would always be 0); use "
                "reward_mode='deliveries'"
            )

    def tunnels_for_map(self, map_budget: int | None) -> int | None:
        """The starting tunnel budget on a map whose own budget is ``map_budget``."""

        if map_budget is None or self.tunnel_budget is None:
            return map_budget
        return self.tunnel_budget

    @property
    def is_legacy(self) -> bool:
        return self == LEGACY_RULESET


LEGACY_RULESET = Ruleset()
