"""Per-map colours and font: the default look or a city theme.

A map with ``city_data`` (``london@1``) draws with its city's day theme from
``data/cities/<city>.json``: background, water fill and outline, station fill and
outline, the line colours, and Helvetica Neue where the system has it. Every other map
keeps the repo look, so their frames stay byte-identical. ``GameRenderer.draw`` makes
the map's theme active for one frame; painters read ``active()``.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Iterator

from config import screen_color

from .palette import HUD_INK, HUD_MUTED, INK, LINE_PALETTE, STATION_FILL, WATER_COLOR

RGB = tuple[int, int, int]
# The original's text face. It is not redistributable, so only a system copy is used.
_SYSTEM_FONTS = (
    Path("/System/Library/Fonts/HelveticaNeue.ttc"),
    Path("/System/Library/Fonts/Helvetica.ttc"),
)


@dataclass(frozen=True)
class Theme:
    name: str
    background: RGB
    water: RGB
    water_outline: RGB | None
    water_outline_width: int
    station_fill: RGB
    ink: RGB
    hud_ink: RGB
    hud_muted: RGB
    lines: tuple[RGB, ...]
    font_path: str | None


REPO = Theme(
    name="repo",
    background=tuple(screen_color),
    water=WATER_COLOR,
    water_outline=None,
    water_outline_width=0,
    station_fill=STATION_FILL,
    ink=INK,
    hud_ink=HUD_INK,
    hud_muted=HUD_MUTED,
    lines=LINE_PALETTE,
    font_path=None,
)

_active = REPO


def active() -> Theme:
    return _active


@contextmanager
def using(theme: Theme) -> Iterator[Theme]:
    global _active
    previous, _active = _active, theme
    try:
        yield theme
    finally:
        _active = previous


def _rgb(values) -> RGB:
    # One London line colour is stored as (176, 95, 315); Unity clamps a channel to
    # its range when it draws, so clamp here too.
    return tuple(max(0, min(255, int(v))) for v in values)


@cache
def city_theme(city_id: str) -> Theme:
    from cities import _DATA_DIR

    raw = json.loads((_DATA_DIR / f"{city_id}.json").read_text())["theme"]
    water, station = raw["waterColor"], raw["stationColor"]
    ink = _rgb(station["outline"])
    font = next((str(p) for p in _SYSTEM_FONTS if p.is_file()), None)
    return Theme(
        name=raw["name"],
        background=_rgb(raw["backgroundColor"]),
        water=_rgb(water["internal"]),
        water_outline=_rgb(water["outline"]),
        water_outline_width=round(float(water["outlineWidth"])),
        station_fill=_rgb(station["internal"]),
        ink=ink,
        hud_ink=ink,
        hud_muted=tuple(round(c + (255 - c) * 0.45) for c in ink),
        lines=tuple(_rgb(c) for c in raw["lineColors"]),
        font_path=font,
    )


def theme_for(map_definition) -> Theme:
    city_id = getattr(map_definition, "city_data", None)
    return REPO if city_id is None else city_theme(city_id)
