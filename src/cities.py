"""City definitions (``data/cities/*.json``) in simulator world units.

City data uses an upward y axis; the simulator's points down, so a city point
``(x, y)`` maps to ``(CENTER[0] + x, CENTER[1] - y)``. The waterless London task
uses its area rectangles without that flip for compatibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

CENTER = (1600.0, 1200.0)
_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cities"

# Station-spawn type codes: circle, triangle, square, then any special.
_KIND_CODES = {1: 0, 2: 1, 4: 2, 1016: 3}
# Crossing code in a city's initial asset list (line is 1, locomotive 2).
_CROSSING_ASSET = 7

Coordinate = tuple[float, float]


@dataclass(frozen=True)
class CityArea:
    """One placement area: shape odds (circle, triangle, square, special),
    the most specials it may hold, and its candidate station points (all on land)."""

    odds: tuple[float, float, float, float]
    special_maximum: int
    grid: tuple[Coordinate, ...]


@dataclass(frozen=True)
class City:
    city_id: str
    areas: tuple[CityArea, ...]
    # Closed water polygons (non-inverted visual obstacles).
    water: tuple[tuple[Coordinate, ...], ...]
    tunnel_budget: int


def to_world(point) -> Coordinate:
    return (CENTER[0] + float(point[0]), CENTER[1] - float(point[1]))


def _area(raw: dict, label: str) -> CityArea:
    odds = [0.0, 0.0, 0.0, 0.0]
    special_maximum = 0
    for spawn in raw["stationSpawns"]:
        kind = _KIND_CODES.get(spawn["type"])
        if kind is None:
            raise ValueError(
                f"{label}: station-spawn type {spawn['type']} is not one of "
                f"{sorted(_KIND_CODES)}; decode it before using this city"
            )
        odds[kind] = float(spawn["weight"])
        if kind == 3:
            special_maximum = int(spawn["maximum"])
    return CityArea(
        odds=tuple(odds),
        special_maximum=special_maximum,
        grid=tuple(to_world(p) for p in raw["grid"]),
    )


@cache
def load_city(city_id: str) -> City:
    """Load ``data/cities/<city_id>.json``; raise naming the file on a bad entry."""

    path = _DATA_DIR / f"{city_id}.json"
    if not path.is_file():
        available = sorted(p.stem for p in _DATA_DIR.glob("*.json"))
        raise ValueError(f"no city data {path.name!r}; available cities: {available}")
    raw = json.loads(path.read_text())
    label = f"city data {path.name}"
    water = tuple(
        tuple(to_world(p) for p in obstacle["points"])
        for obstacle in raw["obstacles"]
        if obstacle["closed"] and not obstacle["isInverted"] and obstacle["isVisual"]
    )
    return City(
        city_id=city_id,
        areas=tuple(_area(area, label) for area in raw["cityAreas"]),
        water=water,
        tunnel_budget=raw["initialAssets"].count(_CROSSING_ASSET),
    )
