"""GM-09a: versioned map definitions (D-032).

A DATA-ONLY, dependency-light map layer. A :class:`MapDefinition` is an immutable
value describing a map's identity (``map_id`` + ``map_definition_version``) and
its station-shape palette and draw rule; :data:`CLASSIC` is the current (v2)
classic map and :data:`CLASSIC_V1` the pre-v2 uniform-shape rule.

This module imports ONLY ``config`` constants, ``geometry.type`` and the data-only
``cities`` loader — never
``pygame``, ``entity``, or ``mediator`` — so ``get_entity``/``mediator`` consume a
``MapDefinition`` ONE-WAY and the module stays import-safe for every headless/RL
path (there is no map→gameplay import edge to leak or cycle).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from cities import load_city
from config import (
    screen_height,
    screen_width,
    station_common_shape_weights,
    station_opening_shape_type_list,
    station_shape_type_list,
    station_size,
    station_special_shape_type_list,
    station_special_spawn_chance,
    station_special_spawn_start_index,
    station_unique_shape_type_list,
    station_unique_spawn_chance,
    station_unique_spawn_start_index,
)
from geometry.type import ShapeType
from station_schedule import SPECIAL, validate_schedule

_C, _T, _S = ShapeType.CIRCLE, ShapeType.TRIANGLE, ShapeType.RECT

# A terrain rect is a deeply-immutable (left, top, right, bottom) tuple of floats.
Rect = tuple[float, float, float, float]


def _coerce_rects(rects: Iterable, name: str) -> tuple[Rect, ...]:
    """Coerce a sequence of (left, top, right, bottom) rects to immutable tuples,
    validating positive area and finiteness (a degenerate region would hang the
    region-aware spawn or paint nothing)."""
    coerced: list[Rect] = []
    for rect in rects:
        values = tuple(rect)
        if len(values) != 4:
            raise ValueError(
                f"{name} rect must be (left, top, right, bottom); got {rect!r}"
            )
        left, top, right, bottom = (float(v) for v in values)
        if not all(
            v == v and abs(v) != float("inf") for v in (left, top, right, bottom)
        ):
            raise ValueError(f"{name} rect coordinates must be finite; got {rect!r}")
        if right <= left or bottom <= top:
            raise ValueError(f"{name} rect must have positive area; got {rect!r}")
        coerced.append((left, top, right, bottom))
    return tuple(coerced)


@dataclass(frozen=True)
class MapDefinition:
    """An immutable map identity + station-shape palette + terrain.

    Palette and terrain fields are deeply immutable ``tuple``s (not mutable
    ``config`` lists/caller lists). ``spawn_regions`` are the (eroded) land rects
    where stations may spawn; ``rivers`` are obstacle-band rects to RENDER. Both
    default empty, so the region-less CLASSIC map draws byte-identically and paints
    no terrain. Station counts stay global (deferred to the progression unit).
    """

    map_id: str
    map_definition_version: int
    shape_types: tuple[ShapeType, ...]
    unique_shape_types: tuple[ShapeType, ...]
    unique_spawn_start_index: int
    unique_spawn_chance: float
    spawn_regions: tuple[Rect, ...] = ()
    rivers: tuple[Rect, ...] = ()
    # The finite tunnel/bridge budget for crossing this map's rivers (GM-09c).
    # None = unbounded (no river to cross, e.g. CLASSIC); an int caps the total
    # river crossings across all lines.
    tunnel_budget: int | None = None
    # Station-shape draw rule. None (map-definition v1) draws a common shape
    # uniformly and may override it with an unused special; a weight per
    # ``shape_types`` entry (v2) deals ``opening_shape_types`` first, then draws
    # an unused special or a weighted common shape. Each special appears at most
    # once under both rules.
    shape_weights: tuple[float, ...] | None = None
    opening_shape_types: tuple[ShapeType, ...] = ()
    # Map-definition v3: the city's station-spawn schedule (station_schedule.py). When
    # set, stations open over time by its phases instead of by deliveries, and their
    # shapes are dealt from its phase bags after the opening deal.
    station_schedule: tuple | None = None
    # Map-definition v4: the least distance in pixels between two stations' centres
    # (None: no minimum, as before). The fixed-screen layout fits 128 stations only
    # at about 80 px, rather than using 100 world units and a growing view.
    min_station_separation: float | None = None

    # World coordinates independent of the fixed player screen.
    world_layout: bool = False
    world_center: tuple[float, float] = (0.0, 0.0)
    # A city (``cities.load_city``) whose areas and point grids
    # place this map's stations, and its closed water polygons in world units.
    city_data: str | None = None
    water: tuple[tuple[tuple[float, float], ...], ...] = ()

    def _coerce_water(self) -> tuple[tuple[tuple[float, float], ...], ...]:
        polygons = []
        for index, polygon in enumerate(self.water):
            points = tuple((float(x), float(y)) for x, y in polygon)
            if len(points) < 3 or not all(
                abs(v) < float("inf") for point in points for v in point
            ):
                raise ValueError(
                    f"map {self.map_id!r}@{self.map_definition_version}: water "
                    f"polygon {index} needs at least 3 finite (x, y) points; got "
                    f"{len(points)}"
                )
            polygons.append(points)
        return tuple(polygons)

    def _validate_shape_rule(self) -> None:
        label = f"map {self.map_id!r}@{self.map_definition_version}"
        if self.shape_weights is None:
            if self.opening_shape_types:
                raise ValueError(
                    f"{label}: opening_shape_types needs shape_weights (the v1 "
                    "uniform draw has no opening deal); set both or neither"
                )
            return
        weights = tuple(self.shape_weights)
        object.__setattr__(self, "shape_weights", weights)
        if len(weights) != len(self.shape_types):
            raise ValueError(
                f"{label}: shape_weights has {len(weights)} entries but shape_types "
                f"has {len(self.shape_types)}; give one weight per common shape"
            )
        for shape_type, weight in zip(self.shape_types, weights):
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not 0 < weight < float("inf")
            ):
                raise ValueError(
                    f"{label}: weight for {shape_type.name} must be a positive "
                    f"finite number; got {weight!r}"
                )
        for shape_type in self.opening_shape_types:
            if shape_type not in self.shape_types:
                raise ValueError(
                    f"{label}: opening shape {shape_type.name} is not one of the "
                    f"common shape_types {[s.name for s in self.shape_types]}"
                )

    def __post_init__(self) -> None:
        # Enforce deep immutability rather than trust the caller: coerce the
        # palettes AND terrain rects to tuples so a future author passing a list
        # still gets an immutable, validated definition. frozen=True needs
        # object.__setattr__.
        object.__setattr__(self, "shape_types", tuple(self.shape_types))
        object.__setattr__(self, "unique_shape_types", tuple(self.unique_shape_types))
        object.__setattr__(
            self, "spawn_regions", _coerce_rects(self.spawn_regions, "spawn_regions")
        )
        object.__setattr__(self, "rivers", _coerce_rects(self.rivers, "rivers"))
        object.__setattr__(self, "water", self._coerce_water())
        object.__setattr__(self, "opening_shape_types", tuple(self.opening_shape_types))
        self._validate_shape_rule()
        if self.station_schedule is not None:
            object.__setattr__(
                self,
                "station_schedule",
                validate_schedule(
                    self.station_schedule,
                    self.shape_types,
                    f"map {self.map_id!r}@{self.map_definition_version}",
                ),
            )
        separation = self.min_station_separation
        if separation is not None and (
            isinstance(separation, bool)
            or not isinstance(separation, (int, float))
            or not 0 < separation < float("inf")
        ):
            raise ValueError(
                f"map {self.map_id!r}@{self.map_definition_version}: "
                f"min_station_separation is {separation!r}; give a positive number of "
                "pixels, or None for no minimum"
            )
        budget = self.tunnel_budget
        if budget is not None and (
            isinstance(budget, bool) or not isinstance(budget, int) or budget < 0
        ):
            raise ValueError(
                f"tunnel_budget must be None or a non-negative integer; got {budget!r}"
            )


CLASSIC_V1 = MapDefinition(
    map_id="classic",
    map_definition_version=1,
    shape_types=tuple(station_shape_type_list),
    unique_shape_types=tuple(station_unique_shape_type_list),
    unique_spawn_start_index=station_unique_spawn_start_index,
    unique_spawn_chance=station_unique_spawn_chance,
)

# The first alternate map (GM-09b): a single vertical river down the screen centre
# splitting the play area into two land banks. The render band is the river's full
# height; the spawn banks are ERODED inward by station_size so a 30px station glyph
# never overlaps the water (only the river's x-band is excluded — the vertical river
# constrains x only, and get_random_position already applies the y padding).
_RIVER_HALF_WIDTH = 0.04 * screen_width
_RIVER_LEFT = 0.5 * screen_width - _RIVER_HALF_WIDTH
_RIVER_RIGHT = 0.5 * screen_width + _RIVER_HALF_WIDTH
_RIVER_BAND: Rect = (_RIVER_LEFT, 0.0, _RIVER_RIGHT, float(screen_height))
_LEFT_BANK: Rect = (0.0, 0.0, _RIVER_LEFT - station_size, float(screen_height))
_RIGHT_BANK: Rect = (
    _RIVER_RIGHT + station_size,
    0.0,
    float(screen_width),
    float(screen_height),
)

RIVER_V1 = MapDefinition(
    map_id="river",
    map_definition_version=1,
    shape_types=tuple(station_shape_type_list),
    unique_shape_types=tuple(station_unique_shape_type_list),
    unique_spawn_start_index=station_unique_spawn_start_index,
    unique_spawn_chance=station_unique_spawn_chance,
    spawn_regions=(_LEFT_BANK, _RIGHT_BANK),
    rivers=(_RIVER_BAND,),
    # A finite tunnel budget makes the river a real constraint while leaving a
    # connected cross-river network buildable (tunable; verified playable).
    tunnel_budget=3,
)

# The second alternate map (GM-09d): two vertical rivers -- a delta's twin channels
# -- splitting the play area into THREE land banks (left, mid, right). A line
# spanning the whole map crosses both channels and so uses TWO tunnels, exercising
# the multi-band crossing count and the finite budget more than the single RIVER.
# Each bank is eroded inward by station_size so a station's CENTER clears the water
# by station_size (a glyph extremity may still touch a band edge by a pixel, exactly
# as on RIVER -- shared erosion, not DELTA-specific). The two channels sit at 0.32
# and 0.68 of the width, leaving a positive-width mid bank (~516px at 1920x1080);
# like RIVER these bands assume a screen wide enough that _coerce_rects' positive-area
# check holds -- true for every shipped resolution. The budget stays generous enough
# to connect all three banks.
_DELTA_HALF_WIDTH = 0.03 * screen_width
_DELTA_C1 = 0.32 * screen_width
_DELTA_C2 = 0.68 * screen_width
_DELTA_R1: Rect = (
    _DELTA_C1 - _DELTA_HALF_WIDTH,
    0.0,
    _DELTA_C1 + _DELTA_HALF_WIDTH,
    float(screen_height),
)
_DELTA_R2: Rect = (
    _DELTA_C2 - _DELTA_HALF_WIDTH,
    0.0,
    _DELTA_C2 + _DELTA_HALF_WIDTH,
    float(screen_height),
)
_DELTA_LEFT_BANK: Rect = (
    0.0,
    0.0,
    _DELTA_C1 - _DELTA_HALF_WIDTH - station_size,
    float(screen_height),
)
_DELTA_MID_BANK: Rect = (
    _DELTA_C1 + _DELTA_HALF_WIDTH + station_size,
    0.0,
    _DELTA_C2 - _DELTA_HALF_WIDTH - station_size,
    float(screen_height),
)
_DELTA_RIGHT_BANK: Rect = (
    _DELTA_C2 + _DELTA_HALF_WIDTH + station_size,
    0.0,
    float(screen_width),
    float(screen_height),
)

DELTA_V1 = MapDefinition(
    map_id="delta",
    map_definition_version=1,
    shape_types=tuple(station_shape_type_list),
    unique_shape_types=tuple(station_unique_shape_type_list),
    unique_spawn_start_index=station_unique_spawn_start_index,
    unique_spawn_chance=station_unique_spawn_chance,
    spawn_regions=(_DELTA_LEFT_BANK, _DELTA_MID_BANK, _DELTA_RIGHT_BANK),
    rivers=(_DELTA_R1, _DELTA_R2),
    # Two channels to cross: a full-span line uses two tunnels. The budget stays
    # generous enough to connect all three banks (tunable; verified playable).
    tunnel_budget=4,
)

# The third alternate map (GM-09e): a single central LAKE -- a bounded water body
# that spans NO screen edge. Because it is bounded, a line can OFTEN be routed AROUND
# it (a hop bends only per the octilinear rule, so a dry detour usually needs an
# intermediate station beside the lake) as well as tunneled straight through -- more
# routing freedom than the full-screen RIVER/DELTA channels, where a far-bank station is unreachable
# without a crossing. This exercises a PARTIAL band (bounded in both x AND y): a line
# whose centerline passes through the lake spends a tunnel; a line routed around it
# spends none. The land is a frame of four overlapping strips (each eroded from the
# lake so a station's CENTER clears the water by station_size). The tunnel budget
# still limits TOTAL crossings exactly as on the rivers -- a station whose only routes
# cross the lake needs a tunnel, so at an exhausted budget the player must reroute or
# remove a line to free one; the lake merely makes crossings often (not always)
# avoidable.
_LAKE_LEFT_X = 0.40 * screen_width
_LAKE_RIGHT_X = 0.60 * screen_width
_LAKE_TOP_Y = 0.34 * screen_height
_LAKE_BOTTOM_Y = 0.66 * screen_height
_LAKE: Rect = (_LAKE_LEFT_X, _LAKE_TOP_Y, _LAKE_RIGHT_X, _LAKE_BOTTOM_Y)
_LAKE_TOP_BANK: Rect = (0.0, 0.0, float(screen_width), _LAKE_TOP_Y - station_size)
_LAKE_BOTTOM_BANK: Rect = (
    0.0,
    _LAKE_BOTTOM_Y + station_size,
    float(screen_width),
    float(screen_height),
)
_LAKE_LEFT_BANK: Rect = (0.0, 0.0, _LAKE_LEFT_X - station_size, float(screen_height))
_LAKE_RIGHT_BANK: Rect = (
    _LAKE_RIGHT_X + station_size,
    0.0,
    float(screen_width),
    float(screen_height),
)

LAKE_V1 = MapDefinition(
    map_id="lake",
    map_definition_version=1,
    shape_types=tuple(station_shape_type_list),
    unique_shape_types=tuple(station_unique_shape_type_list),
    unique_spawn_start_index=station_unique_spawn_start_index,
    unique_spawn_chance=station_unique_spawn_chance,
    spawn_regions=(
        _LAKE_TOP_BANK,
        _LAKE_BOTTOM_BANK,
        _LAKE_LEFT_BANK,
        _LAKE_RIGHT_BANK,
    ),
    rivers=(_LAKE,),
    # Crossing the lake is often a shortcut vs a longer detour, so the budget mostly
    # caps shortcuts -- but it still limits TOTAL crossings, so a station whose only
    # routes cross the lake is gated until a tunnel is freed (as on the rivers).
    tunnel_budget=3,
)


def _with_original_shape_odds(legacy: MapDefinition) -> MapDefinition:
    """The v2 of a map: same terrain, weighted station shapes and an opening deal."""
    return replace(
        legacy,
        map_definition_version=2,
        shape_types=tuple(shape for shape, _weight in station_common_shape_weights),
        shape_weights=tuple(weight for _shape, weight in station_common_shape_weights),
        opening_shape_types=tuple(station_opening_shape_type_list),
        unique_shape_types=tuple(station_special_shape_type_list),
        unique_spawn_start_index=station_special_spawn_start_index,
        unique_spawn_chance=station_special_spawn_chance,
    )


# London's station-spawn schedule:
# seven days of three circles and two triangles, then
# thirteen days adding a square and a special, then sixteen days (repeating) with two
# specials. London's specials are a pentagon, diamond, star, cross and wedge; this repo
# has no wedge, so it is left out.
LONDON_STATION_SCHEDULE = (
    (7, 0.0, (_C, _C, _C, _T, _T)),
    (13, 0.25, (_C, _C, _C, _C, _C, _T, _T, _S, SPECIAL)),
    (16, 0.5, (_C, _C, _C, _C, _C, _T, _T, _S, SPECIAL, SPECIAL)),
)
LONDON_SPECIAL_SHAPES = (
    ShapeType.PENTAGON,
    ShapeType.DIAMOND,
    ShapeType.STAR,
    ShapeType.CROSS,
)


# The current definitions. Every v1 stays registered so its saves, leaderboard
# entries, RL manifests and replays keep resolving to the shapes they drew.
CLASSIC = _with_original_shape_odds(CLASSIC_V1)
RIVER = _with_original_shape_odds(RIVER_V1)
DELTA = _with_original_shape_odds(DELTA_V1)
LAKE = _with_original_shape_odds(LAKE_V1)
# classic@3: CLASSIC's terrain and opening deal with London's schedule and specials.
# Reached only by its exact version (the mm-current-3 rules preset), never by
# map_by_id: a save cannot yet hold the schedule's opening times.
CLASSIC_V3 = replace(
    CLASSIC,
    map_definition_version=3,
    unique_shape_types=LONDON_SPECIAL_SHAPES,
    station_schedule=LONDON_STATION_SCHEDULE,
)
# classic@4: classic@3 with stations kept at least 80 px apart, so the 128-station
# cap fits this fixed screen without overlapping.
CLASSIC_V4 = replace(CLASSIC_V3, map_definition_version=4, min_station_separation=80)

LONDON_WATERLESS = replace(
    CLASSIC_V4,
    map_id="london-waterless",
    map_definition_version=1,
    unique_shape_types=(*LONDON_SPECIAL_SHAPES, ShapeType.WEDGE),
    min_station_separation=100,
    world_layout=True,
    world_center=(1600.0, 1200.0),
)

# london@1: London built from data/cities/london.json: stations on the
# area point grids, the Thames as a water polygon, and the city's three
# starting crossings. The data's y axis is flipped by cities.to_world.
LONDON = replace(
    LONDON_WATERLESS,
    map_id="london",
    map_definition_version=1,
    city_data="london",
    water=load_city("london").water,
    tunnel_budget=load_city("london").tunnel_budget,
)

_REGISTRY: dict[tuple[str, int], MapDefinition] = {
    (definition.map_id, definition.map_definition_version): definition
    for definition in (CLASSIC_V1, RIVER_V1, DELTA_V1, LAKE_V1)
    + (CLASSIC, RIVER, DELTA, LAKE)
    + (CLASSIC_V3, CLASSIC_V4, LONDON_WATERLESS, LONDON)
}


def resolve_map(map_id: str, map_definition_version: int) -> MapDefinition:
    """Return the map definition for an EXACT ``(map_id, version)`` pair.

    Version-aware: an id-only lookup could silently run the wrong version, so a
    mismatch raises a clear, named error rather than falling back to another map.
    """
    definition = _REGISTRY.get((map_id, map_definition_version))
    if definition is not None:
        return definition
    known_ids = sorted({registered_id for (registered_id, _v) in _REGISTRY})
    if map_id not in known_ids:
        raise ValueError(f"unknown map id {map_id!r}; known maps: {known_ids}")
    versions = sorted(v for (registered_id, v) in _REGISTRY if registered_id == map_id)
    raise ValueError(
        f"unsupported version {map_definition_version} for map {map_id!r}; "
        f"supported versions: {versions}"
    )


def map_by_id(map_id: str) -> MapDefinition:
    """Return the CURRENT (highest-version) definition for a map id.

    For the CLI, which names a map by id; the definition version is the map's
    current version. Raises a clear, named error for an unknown id.
    """
    matches = [
        definition
        for (registered_id, _v), definition in _REGISTRY.items()
        if registered_id == map_id and definition.station_schedule is None
    ]
    if not matches:
        known_ids = sorted({registered_id for (registered_id, _v) in _REGISTRY})
        raise ValueError(f"unknown map id {map_id!r}; known maps: {known_ids}")
    return max(matches, key=lambda definition: definition.map_definition_version)


KNOWN_MAP_IDS: tuple[str, ...] = tuple(
    sorted(
        {
            definition.map_id
            for definition in _REGISTRY.values()
            if not definition.world_layout
        }
    )
)
