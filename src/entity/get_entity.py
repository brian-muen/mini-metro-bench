import random
from typing import List

from config import (
    screen_height,
    screen_width,
    station_color,
    station_shape_type_list,
    station_size,
    station_unique_shape_type_list,
    station_unique_spawn_chance,
    station_unique_spawn_start_index,
)
from entity.metro import Metro
from entity.station import Station
from geometry.point import Point
from geometry.type import ShapeType
from simulation_context import SimulationContext
from station_schedule import deal_shapes
from utils import get_random_position, get_random_station_shape, get_shape_from_type

_MAX_SPAWN_TRIES = 64
# Draws a separated placement may spend before keeping its roomiest one; generous,
# because the last of 128 stations has to find one of the few gaps left.
_MAX_SEPARATION_TRIES = 1024


def _point_in_rects(position: Point, rects) -> bool:
    return any(
        left <= position.left <= right and top <= position.top <= bottom
        for (left, top, right, bottom) in rects
    )


def _sample_position(context: SimulationContext | None, spawn_regions) -> Point:
    # One candidate position. When the map defines spawn regions (a river map),
    # REJECT and redraw a candidate that lands outside every region so a station
    # never spawns in the water; the retry is per-candidate and BOUNDED, raising a
    # named error rather than hanging on a degenerate region. A region-less map
    # (CLASSIC: empty regions) returns the FIRST draw unconditionally, drawing
    # byte-identically to the pre-region code (the `not spawn_regions` fast path is
    # falsy for both None and the empty tuple CLASSIC actually passes).
    for _ in range(_MAX_SPAWN_TRIES):
        position = (
            get_random_position(screen_width, screen_height)
            if context is None
            else get_random_position(screen_width, screen_height, context=context)
        )
        if not spawn_regions or _point_in_rects(position, spawn_regions):
            return position
    raise ValueError(
        "could not place a station inside the map's spawn regions after "
        f"{_MAX_SPAWN_TRIES} attempts; regions={spawn_regions!r}"
    )


def _nearest_squared_distance(candidate: Point, positions: List[Point]) -> float:
    return min(
        (candidate.left - p.left) ** 2 + (candidate.top - p.top) ** 2 for p in positions
    )


def _clears(candidate: Point, positions: List[Point], squared_gap: float) -> bool:
    return all(
        (candidate.left - p.left) ** 2 + (candidate.top - p.top) ** 2 >= squared_gap
        for p in positions
    )


def _separated_sample(
    context: SimulationContext | None,
    spawn_regions,
    existing_positions: List[Point],
    min_separation: float,
) -> tuple[Point, bool]:
    """A draw that clears every station by ``min_separation``, and whether it does.

    When the map is too full for that within the bound, returns the roomiest draw
    and False rather than hang.
    """

    squared_gap = min_separation**2
    best: Point | None = None
    best_gap = -1.0
    for _ in range(_MAX_SEPARATION_TRIES):
        candidate = _sample_position(context, spawn_regions)
        if _clears(candidate, existing_positions, squared_gap):
            return candidate, True
        gap = _nearest_squared_distance(candidate, existing_positions)
        if gap > best_gap:
            best, best_gap = candidate, gap
    assert best is not None
    return best, False


def get_station_spawn_position(
    existing_positions: List[Point],
    context: SimulationContext | None = None,
    *,
    spawn_regions=(),
    min_separation: float | None = None,
) -> Point:
    if not existing_positions:
        return _sample_position(context, spawn_regions)

    center_left = sum(position.left for position in existing_positions) / len(
        existing_positions
    )
    center_top = sum(position.top for position in existing_positions) / len(
        existing_positions
    )
    if min_separation is None:
        candidate_positions = [
            _sample_position(context, spawn_regions) for _ in range(8)
        ]
    else:
        # Choose among candidates that clear the gap. Once one exhausts its draws the
        # map is that full: stop drawing (the rest would fail too) and, if no earlier
        # candidate cleared, take that roomiest draw.
        candidate_positions = []
        for _ in range(8):
            candidate, clear = _separated_sample(
                context, spawn_regions, existing_positions, min_separation
            )
            if not clear:
                candidate_positions = candidate_positions or [candidate]
                break
            candidate_positions.append(candidate)
    candidate_weights = [
        1
        / (
            1
            + ((candidate.left - center_left) ** 2 + (candidate.top - center_top) ** 2)
            ** 0.5
        )
        for candidate in candidate_positions
    ]
    random_source = context.python_random if context is not None else random
    return random_source.choices(candidate_positions, weights=candidate_weights, k=1)[0]


def get_random_station(
    shape_type: ShapeType | None = None,
    existing_positions: List[Point] | None = None,
    context: SimulationContext | None = None,
    *,
    spawn_regions=(),
    min_separation: float | None = None,
) -> Station:
    shape = (
        get_shape_from_type(shape_type, station_color, station_size)
        if shape_type is not None
        else get_random_station_shape(context)
    )
    position = get_station_spawn_position(
        existing_positions or [],
        context=context,
        spawn_regions=spawn_regions,
        min_separation=min_separation,
    )
    return Station(shape, position)


def get_random_stations(
    num: int,
    context: SimulationContext | None = None,
    *,
    shape_types: List[ShapeType] | tuple[ShapeType, ...] | None = None,
    unique_shape_types: List[ShapeType] | tuple[ShapeType, ...] | None = None,
    unique_spawn_start_index: int | None = None,
    unique_spawn_chance: float | None = None,
    spawn_regions=(),
    shape_weights: tuple[float, ...] | None = None,
    opening_shape_types: tuple[ShapeType, ...] = (),
    station_schedule: tuple | None = None,
    min_separation: float | None = None,
) -> List[Station]:
    # A map definition supplies the shape palette one-way; every param defaults to
    # the current config global, so callers that pass none draw byte-identically.
    # None sentinels (not mutable defaults) keep the config lists the single
    # source of truth without a mutable-default-argument trap.
    if shape_types is None:
        shape_types = station_shape_type_list
    if unique_shape_types is None:
        unique_shape_types = station_unique_shape_type_list
    if unique_spawn_start_index is None:
        unique_spawn_start_index = station_unique_spawn_start_index
    if unique_spawn_chance is None:
        unique_spawn_chance = station_unique_spawn_chance
    stations: List[Station] = []
    station_positions: List[Point] = []
    used_unique_shape_types: set[ShapeType] = set()
    random_source = context.python_random if context is not None else random
    dealt = (
        deal_shapes(
            station_schedule,
            total=num,
            opening=opening_shape_types,
            specials=unique_shape_types,
            rng=random_source,
            fallback=shape_types[0],
        )
        if station_schedule is not None
        else None
    )
    opening = (
        list(opening_shape_types) if shape_weights is not None and dealt is None else []
    )
    if opening:
        random_source.shuffle(opening)
    for station_idx in range(num):
        if dealt is not None:
            shape_type = dealt[station_idx]
        elif shape_weights is None:
            shape_type = _draw_legacy_shape_type(
                random_source,
                station_idx,
                shape_types,
                unique_shape_types,
                used_unique_shape_types,
                unique_spawn_start_index,
                unique_spawn_chance,
            )
        elif station_idx < len(opening):
            shape_type = opening[station_idx]
        else:
            shape_type = _draw_weighted_shape_type(
                random_source,
                station_idx,
                shape_types,
                shape_weights,
                unique_shape_types,
                used_unique_shape_types,
                unique_spawn_start_index,
                unique_spawn_chance,
            )
        station = get_random_station(
            shape_type,
            existing_positions=station_positions,
            context=context,
            spawn_regions=spawn_regions,
            min_separation=min_separation,
        )
        stations.append(station)
        station_positions.append(station.position)
    return stations


def _unused_unique_shape_types(unique_shape_types, used_unique_shape_types):
    return [
        unique_shape_type
        for unique_shape_type in unique_shape_types
        if unique_shape_type not in used_unique_shape_types
    ]


def _draw_legacy_shape_type(
    random_source,
    station_idx,
    shape_types,
    unique_shape_types,
    used_unique_shape_types,
    unique_spawn_start_index,
    unique_spawn_chance,
) -> ShapeType:
    # Map-definition v1: the draw order (common choice, then the special roll)
    # is part of every v1 save's and replay's RNG stream; keep it byte-identical.
    shape_type = random_source.choice(shape_types)
    if (
        station_idx >= unique_spawn_start_index
        and random_source.random() < unique_spawn_chance
    ):
        available = _unused_unique_shape_types(
            unique_shape_types, used_unique_shape_types
        )
        if available:
            shape_type = random_source.choice(available)
            used_unique_shape_types.add(shape_type)
    return shape_type


def _draw_weighted_shape_type(
    random_source,
    station_idx,
    shape_types,
    shape_weights,
    unique_shape_types,
    used_unique_shape_types,
    unique_spawn_start_index,
    unique_spawn_chance,
) -> ShapeType:
    # Map-definition v2: roll for an unused special only while one remains, then
    # fall back to one weighted common draw.
    if station_idx >= unique_spawn_start_index:
        available = _unused_unique_shape_types(
            unique_shape_types, used_unique_shape_types
        )
        if available and random_source.random() < unique_spawn_chance:
            shape_type = random_source.choice(available)
            used_unique_shape_types.add(shape_type)
            return shape_type
    return random_source.choices(shape_types, weights=shape_weights)[0]


def get_metros(num: int) -> List[Metro]:
    metros: List[Metro] = []
    for _ in range(num):
        metros.append(Metro())
    return metros
