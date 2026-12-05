"""A city's station-spawn schedule: when new stations open and which shape each takes.

Each city has an ordered list of phases: duration, randomness and station types.
Each phase opens the stations in its type list over its duration in in-game days;
a phase with no types is a pause; and the last phase
repeats once the list runs out. ``maps.LONDON_STATION_SCHEDULE`` defines London's phases.

Two parts of the schedule are modelling assumptions rather than verified behavior:
a phase's stations open at evenly spaced slots, each moved by up to half the phase's
randomness fraction of a slot either way; and a phase's shapes are dealt in
a shuffled order. ``SPECIAL`` draws one of the map's special shapes not used yet (each at
most once), falling back to a circle when none is left.

Stdlib and config only, so maps and entity generation can import it without a cycle.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from config import framerate
from geometry.type import ShapeType

# One in-game day lasts 20 s at 1x speed.
DAY_LENGTH_SECONDS = 20
DAY_LENGTH_STEPS = DAY_LENGTH_SECONDS * framerate
# Placeholder in a phase's types for "one of the city's special shapes".
SPECIAL = None

Phase = tuple[int, float, tuple[ShapeType | None, ...]]


def validate_schedule(
    schedule: Sequence[Phase], common_shapes: Sequence[ShapeType], label: str
) -> tuple[Phase, ...]:
    """Return ``schedule`` as nested tuples, or raise naming the bad phase and why."""

    phases = tuple(
        (days, randomness, tuple(types)) for days, randomness, types in schedule
    )
    if not phases:
        raise ValueError(f"{label}: station_schedule needs at least one phase")
    for index, (days, randomness, types) in enumerate(phases):
        where = f"{label}: station_schedule phase {index}"
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise ValueError(
                f"{where} lasts {days!r} days; give a positive whole number"
            )
        if (
            isinstance(randomness, bool)
            or not isinstance(randomness, (int, float))
            or not 0 <= randomness <= 1
        ):
            raise ValueError(f"{where} has randomness {randomness!r}; give 0 to 1")
        for shape in types:
            if shape is not SPECIAL and shape not in common_shapes:
                raise ValueError(
                    f"{where} opens a {shape!r} station, which is not one of the map's "
                    f"common shapes {[s.name for s in common_shapes]} or SPECIAL"
                )
    if not phases[-1][2]:
        raise ValueError(
            f"{label}: the last station_schedule phase repeats forever, so it must open "
            "at least one station; end the schedule with a non-empty phase"
        )
    return phases


def _repeating(schedule: Sequence[Phase]) -> Iterator[Phase]:
    yield from schedule
    while True:
        yield schedule[-1]


def deal_shapes(
    schedule: Sequence[Phase],
    *,
    total: int,
    opening: Sequence[ShapeType],
    specials: Sequence[ShapeType],
    rng: Any,
    fallback: ShapeType = ShapeType.CIRCLE,
) -> list[ShapeType]:
    """The shape of every station in opening order: the opening deal, then each phase.

    ``fallback`` is the shape a SPECIAL takes once every special is used.
    """

    shapes = list(opening)
    rng.shuffle(shapes)
    used: set[ShapeType] = set()
    for _days, _randomness, types in _repeating(schedule):
        bag = list(types)
        rng.shuffle(bag)
        for shape in bag:
            if len(shapes) >= total:
                return shapes
            if shape is SPECIAL:
                unused = [s for s in specials if s not in used]
                shape = rng.choice(unused) if unused else fallback
                used.add(shape)
            shapes.append(shape)
    return shapes  # unreachable: the last phase is non-empty


def unlock_steps(
    schedule: Sequence[Phase], *, total: int, initial: int, rng: Any
) -> list[int]:
    """The step at which each station after the opening ones opens."""

    steps: list[int] = []
    start = 0
    for days, randomness, types in _repeating(schedule):
        length = days * DAY_LENGTH_STEPS
        if types:
            slot = length / len(types)
            for k in range(len(types)):
                if initial + len(steps) >= total:
                    return steps
                jitter = (rng.random() - 0.5) * randomness * slot if randomness else 0
                # Never before the previous station: stations open in dealt order, so
                # a deadline jittered back across a phase boundary would open the
                # earlier phase's station at the later one's time.
                earliest = steps[-1] if steps else 1
                steps.append(max(earliest, round(start + slot * (k + 1) + jitter)))
        start += length
    return steps  # unreachable: the last phase is non-empty


def advance(host: Any) -> None:
    """Open every scheduled station whose time has come (no-op without a schedule)."""

    if host.station_unlock_steps and not host.is_game_over:
        host._progression.elapsed_steps = host.steps
        host.update_unlocked_num_stations()


def initial_unlock_steps(host: Any) -> tuple[int, ...]:
    """Draw the opening step of each scheduled station and hand them to progression."""

    schedule = host.map_definition.station_schedule
    if schedule is None:
        return ()
    opening = len(host.map_definition.opening_shape_types)
    if opening != host.initial_num_stations:
        raise ValueError(
            f"map {host.map_definition.map_id!r}@"
            f"{host.map_definition.map_definition_version} deals {opening} opening "
            f"shapes but the game opens {host.initial_num_stations} stations; a station "
            "schedule times the stations after the opening deal, so the two must match"
        )
    if host.map_definition.world_layout:
        steps = host.london_unlock_steps
        host._progression.station_unlock_steps = steps
        return steps
    steps = tuple(
        unlock_steps(
            schedule,
            total=host.num_stations,
            initial=host.initial_num_stations,
            rng=host.context.python_random,
        )
    )
    host._progression.station_unlock_steps = steps
    return steps
