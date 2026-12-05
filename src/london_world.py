"""Waterless London world generation and pure camera projection.

Area rectangles and weights define London placement; filled rectangles stand in
for land polygons in this deliberate waterless approximation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cities import load_city
from config import station_color, station_size
from entity.station import Station
from geometry.point import Point
from geometry.type import ShapeType as S
from station_schedule import DAY_LENGTH_STEPS, SPECIAL, _repeating
from utils import get_shape_from_type

CENTER = (1600.0, 1200.0)
# Area (x,y,width,height), followed by circle/triangle/square/special weights.
AREAS = (
    ((26, -918, 1500, 918), (1, 0.2, 0, 0.5)),
    ((-1274, -918, 1300, 918), (1, 0.1, 0, 0)),
    ((-454, -568, 730, 568), (0.2, 1, 0, 0)),
    ((-54, -258, 930, 640), (1, 0.75, 0.2, 0.5)),
    ((76, -168, 1450, 1400), (1, 0.5, 0, 1)),
    ((-1374, 382, 1450, 850), (1, 0.5, 0, 1)),
    ((-1374, -518, 1374, 900), (0.2, 1, 0.4, 0.5)),
    ((-594, -78, 594, 460), (0, 0.4, 1, 0.75)),
)
SPECIAL_MAXIMA = (2, 0, 0, 1, 1, 1, 1, 1)


def station_plan(host: Any) -> tuple[list[S], tuple[int, ...]]:
    rng = host.context.python_random
    shapes = list(host.map_definition.opening_shape_types)
    rng.shuffle(shapes)
    times: list[int] = []
    used: set[S] = set()
    start = 0
    for days, randomness, types in _repeating(host.map_definition.station_schedule):
        bag = list(types)
        rng.shuffle(bag)
        if not bag:
            start += days * 24
            continue
        slot = days * 24 // len(bag)
        end = start + slot * len(bag)
        random_times = sorted(rng.randrange(start, end) for _ in bag)
        for index, shape in enumerate(bag):
            if len(shapes) >= host.num_stations:
                return shapes, tuple(times)
            regular = start + slot // 2 + slot * index
            hour = round((1 - randomness) * regular + randomness * random_times[index])
            if shape is SPECIAL:
                remaining = [
                    s for s in host.map_definition.unique_shape_types if s not in used
                ]
                # Exhaustion/replacement fidelity remains unverified; retain the
                # explicit circle fallback of preceding presets.
                shape = rng.choice(remaining) if remaining else S.CIRCLE
                used.add(shape)
            shapes.append(shape)
            times.append(hour * (DAY_LENGTH_STEPS // 24))
        start = end
    raise RuntimeError("London station plan exhausted its repeating phase")


def zoom(time_ms: int) -> float:
    """London's 1-day delay and 69-day cosine/power zoom curve."""
    t = min(1, max(0, (time_ms / 1000 - 20) / 1380))
    early = 1.2 + (0.5 - 1.2) * (1 - math.cos(math.pi * t**0.58)) / 2
    late = 1.2 + (0.5 - 1.2) * (1 - math.cos(math.pi * t**0.375)) / 2
    blend = min(t / 0.1, 1)
    return early + (late - early) * blend


def expansion_bounds(step: int) -> tuple[float, float, float, float]:
    """London zoom-sized placement window over filled area rectangles.

    Aspect-dependent polygon eligibility is deliberately approximated.
    """
    scale = zoom(round(step * 1000 / 60))
    width, height = 2048 / scale, 1536 / scale
    return (
        CENTER[0] - width / 2,
        CENTER[1] - height / 2,
        CENTER[0] + width / 2,
        CENTER[1] + height / 2,
    )


def create_station_pool(host: Any) -> list[Station]:
    shapes, steps = station_plan(host)
    host.london_unlock_steps = steps
    rng = host.context.python_random
    stations = []
    special_counts = [0] * len(AREAS)
    city = _city(host)
    pool = None if city is None else _GridPool(city)
    for index, shape in enumerate(shapes):
        step = 0 if index < 3 else steps[index - 3]
        window = expansion_bounds(step)
        kind = {S.CIRCLE: 0, S.TRIANGLE: 1, S.RECT: 2}.get(shape, 3)
        if city is not None:
            area_index, point = pool.draw(rng, kind, window, special_counts)
            if area_index is None:
                raise ValueError(
                    f"London cannot place station {index} ({shape.name}): no "
                    "eligible grid point in the expansion window is 100 world "
                    "units from every existing station"
                )
            stations.append(_station(shape, point))
            if kind == 3:
                special_counts[area_index] += 1
            continue
        candidates, weights = [], []
        for area_index, ((x, y, width, height), odds) in enumerate(AREAS):
            if kind == 3 and special_counts[area_index] >= SPECIAL_MAXIMA[area_index]:
                continue
            rect = (
                max(window[0], x + CENTER[0]),
                max(window[1], y + CENTER[1]),
                min(window[2], x + width + CENTER[0]),
                min(window[3], y + height + CENTER[1]),
            )
            if odds[kind] > 0 and rect[2] > rect[0] and rect[3] > rect[1]:
                candidates.append((area_index, rect))
                weights.append(odds[kind] * (rect[2] - rect[0]) * (rect[3] - rect[1]))
        if not candidates:
            raise ValueError(
                f"London cannot place {shape.name} at station {index}: "
                "no eligible area intersects the expansion window"
            )
        for _ in range(4096):
            area_index, (left, top, right, bottom) = rng.choices(candidates, weights)[0]
            point = Point(rng.uniform(left, right), rng.uniform(top, bottom))
            if all(
                math.hypot(point.left - s.position.left, point.top - s.position.top)
                >= 100
                for s in stations
            ):
                break
        else:
            raise ValueError(
                f"London cannot place station {index} ({shape.name}) "
                "100 world units from existing stations after 4096 draws"
            )
        stations.append(_station(shape, point))
        if kind == 3:
            special_counts[area_index] += 1
    return stations


def _city(host: Any):
    city_id = getattr(host.map_definition, "city_data", None)
    return None if city_id is None else load_city(city_id)


def _station(shape: S, point: Point) -> Station:
    station = Station(get_shape_from_type(shape, station_color, station_size), point)
    station.unbounded_waiting = True
    return station


class _GridPool:
    """A city's area point grids (all on land) as station spots.

    An area is drawn with weight (shape odds x its eligible points), the grid
    analogue of the waterless task's odds x clipped rectangle area, then one of
    its eligible points uniformly. Eligible: inside the expansion window and 100
    world units from every placed station, compared as exact squared distances
    on a 50-unit grid. This is an approximation on the candidate points; local
    maxima, occupied-space ranking and 180-unit central separation are not modelled.
    """

    def __init__(self, city):
        self.areas = city.areas
        self.points = [np.array(area.grid, dtype=np.float64) for area in city.areas]
        self.free = [np.ones(len(points), dtype=bool) for points in self.points]

    def draw(self, rng, kind, window, special_counts):
        left, top, right, bottom = window
        areas, eligible, weights = [], [], []
        for index, area in enumerate(self.areas):
            if area.odds[kind] <= 0:
                continue
            if kind == 3 and special_counts[index] >= area.special_maximum:
                continue
            xs, ys = self.points[index][:, 0], self.points[index][:, 1]
            ok = self.free[index] & (xs >= left) & (xs <= right)
            ok &= (ys >= top) & (ys <= bottom)
            spots = np.flatnonzero(ok)
            if len(spots):
                areas.append(index)
                eligible.append(spots)
                weights.append(area.odds[kind] * len(spots))
        if not eligible:
            return None, None
        chosen = rng.choices(range(len(eligible)), weights)[0]
        spots = eligible[chosen]
        x, y = self.points[areas[chosen]][spots[rng.randrange(len(spots))]]
        self.occupy(float(x), float(y))
        return areas[chosen], Point(float(x), float(y))

    def occupy(self, x, y):
        for points, free in zip(self.points, self.free):
            dx, dy = points[:, 0] - x, points[:, 1] - y
            free &= dx * dx + dy * dy >= 100 * 100


def camera(host: Any) -> tuple[float, float, float]:
    """London zoom projected into the player view; left/top and pixels per unit.

    This camera affects presentation only. Distances and train speeds never use it.
    """
    scale = min(1720 / 2048, 850 / 1536) * zoom(host.time_ms)
    water = getattr(host.map_definition, "water", ())
    if water:
        # Never show past the river's nearer end: keep the water running off both
        # sides of the screen.
        xs = [x for polygon in water for x, _ in polygon]
        half = min(CENTER[0] - min(xs), max(xs) - CENTER[0])
        scale = max(scale, 960 / half)
    return (CENTER[0] - 960 / scale, CENTER[1] - 500 / scale, scale)


def observation(host: Any) -> dict:
    left, top, scale = camera(host)
    return {
        "world": {
            "coordinate_system": "world",
            "map": host.map_definition.map_id,
            "camera": {"left": left, "top": top, "scale": scale},
            "water": [
                [list(p) for p in polygon] for polygon in host.map_definition.water
            ],
            "placement_bounds": expansion_bounds(host.steps),
        }
    }


def make_metro():
    """Default train movement in fixed world units."""
    from entity.metro import Metro

    metro = Metro()
    metro.max_speed = metro.speed = 0.130
    metro.acceleration_per_ms = 55 / 1_000_000
    metro.deceleration_per_ms = 110 / 1_000_000
    return metro


def validate_task(host):
    if host.ruleset.london_spawning != host.map_definition.world_layout:
        raise ValueError(
            f"ruleset {host.ruleset.name!r} and map {host.map_definition.map_id!r} "
            "disagree about London world coordinates; use mm-current-6 with its "
            "default london-waterless map, or an earlier preset with a screen-space map"
        )
