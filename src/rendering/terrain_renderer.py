"""GM-09b terrain rendering (D-034).

Paints a map's water bands UNDER the network, called once at the top of
``GameRenderer.draw`` so every consumer — the human loop, the RL pixel
observation, the compat render path, and tests — sees the same terrain. The module
is deterministic (consumes no RNG) and self-contained: a map with no rivers
(CLASSIC) paints nothing, keeping the CLASSIC frame free of terrain. The water
color lives in ``rendering.palette``, not in the balance ``config``, since it is a
render concern.

Where a line crosses water, ``draw_crossings`` repaints the in-water run of the
line as two thin dashed rails over the water, as Mini Metro draws tunnels.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import pygame

from .palette import (
    CROSSING_DASH,
    CROSSING_GAP,
    CROSSING_RAIL_OFFSET,
    CROSSING_RAIL_WIDTH,
    WATER_COLOR,
    display_color,
)
from .theme import active

Position = tuple[float, float]

# Kept as the public water color name existing callers and tests import.
RIVER_COLOR = WATER_COLOR
# The lane is re-covered with water this much wider than the drawn stroke, which
# also hides the network halo (stroke + 6 by default) and its antialiased fringe.
_COVER_MARGIN = 10


def draw_terrain(surface: pygame.Surface, map_definition) -> None:
    """Fill each of the map's river bands. A definition with no ``rivers``
    (CLASSIC, or an attr-less render state) paints nothing."""
    rivers = getattr(map_definition, "rivers", ()) or ()
    for band in rivers:
        left, top, right, bottom = band
        pygame.draw.rect(
            surface,
            RIVER_COLOR,
            pygame.Rect(
                round(left), round(top), round(right - left), round(bottom - top)
            ),
        )
    # City water (london@1) on a world-layout map is projected onto the
    # frame by ``draw_projected_water`` instead, so it is not clipped to the canvas.
    if not getattr(map_definition, "world_layout", False):
        draw_projected_water(surface, map_definition, 0.0, 0.0, 1.0)


def draw_projected_water(surface, map_definition, left, top, scale) -> None:
    """Fill each water polygon at camera ``left``/``top``/``scale`` (pixels per
    world unit). Crossing rails are drawn for bands only; on a polygon a line is
    drawn straight over the water."""
    theme = active()
    width = max(1, round(theme.water_outline_width * scale))
    for polygon in getattr(map_definition, "water", ()) or ():
        points = [((x - left) * scale, (y - top) * scale) for x, y in polygon]
        pygame.draw.polygon(surface, theme.water, points)
        if theme.water_outline is not None and theme.water_outline_width > 0:
            pygame.draw.polygon(surface, theme.water_outline, points, width)


def clip_to_band(
    start: Position, end: Position, band: Sequence[float]
) -> tuple[float, float] | None:
    """Return the ``(t_enter, t_exit)`` parameters of ``start→end`` inside the
    axis-aligned ``band`` (Liang-Barsky), or None for no positive-length overlap."""

    left, top, right, bottom = (float(value) for value in band)
    dx, dy = end[0] - start[0], end[1] - start[1]
    t_enter, t_exit = 0.0, 1.0
    for p, q in (
        (-dx, start[0] - left),
        (dx, right - start[0]),
        (-dy, start[1] - top),
        (dy, bottom - start[1]),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            t_enter = max(t_enter, ratio)
        else:
            t_exit = min(t_exit, ratio)
        if t_enter >= t_exit:
            return None
    # A run lying along a band edge is on dry land (the LAKE edge case
    # ``crossings.segment_crosses_band`` documents): require an interior midpoint.
    mid_x, mid_y = _lerp(start, end, (t_enter + t_exit) / 2)
    if not (left < mid_x < right and top < mid_y < bottom):
        return None
    return (t_enter, t_exit)


def _lerp(start: Position, end: Position, t: float) -> Position:
    return (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)


def _centerline_strokes(path: Any) -> list[tuple[Position, ...]]:
    """One polyline per hop of the path's own centerline (no lane offset)."""

    positions = [
        (float(station.position.left), float(station.position.top))
        for station in getattr(path, "stations", ())
    ]
    hops = list(zip(positions, positions[1:]))
    if getattr(path, "is_looped", False) and len(positions) > 2:
        hops.append((positions[-1], positions[0]))
    geometry = getattr(path, "line_geometry", "straight")
    if geometry == "straight":
        return [(start, end) for start, end in hops]
    # Imported lazily so the package imports both as ``rendering`` and as
    # ``src.rendering`` (see layout.py).
    from line_shapes import lane

    if geometry == "original-routed":
        corners = [segment.corner for segment in getattr(path, "path_segments", ())]
        if len(corners) == len(hops):
            return [
                tuple(lane(geometry, start, end, 0.0, corner))
                for (start, end), corner in zip(hops, corners)
            ]
    return [tuple(lane(geometry, start, end, 0.0)) for start, end in hops]


def _layout_strokes(layout: Any) -> list[tuple[Position, ...]]:
    return [tuple(segment.polyline) for segment in layout.segments]


def _draw_dashed_rail(
    surface: pygame.Surface,
    start: Position,
    end: Position,
    color: tuple[int, int, int],
    phase: float = 0.0,
) -> None:
    """Dashes along ``start -> end``; ``phase`` is how far into the dash pattern
    the run already is, so a bent run keeps one continuous rhythm."""

    length = math.hypot(end[0] - start[0], end[1] - start[1])
    if length <= 0:
        return
    period = CROSSING_DASH + CROSSING_GAP
    # The pattern position of the run start, and where the first dash begins
    # (negative when the run starts inside a gap's tail or mid-dash).
    cycle = phase % period
    distance = -cycle
    while distance < length:
        dash_start = max(0.0, distance)
        dash_end = min(length, distance + CROSSING_DASH)
        if dash_end > dash_start:
            pygame.draw.line(
                surface,
                color,
                _round(_lerp(start, end, dash_start / length)),
                _round(_lerp(start, end, dash_end / length)),
                CROSSING_RAIL_WIDTH,
            )
        distance += period


def _round(point: Position) -> tuple[int, int]:
    return (round(point[0]), round(point[1]))


def _extended(
    start: Position, end: Position, margin: float
) -> tuple[Position, Position]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    return (
        (start[0] - ux * margin, start[1] - uy * margin),
        (end[0] + ux * margin, end[1] + uy * margin),
    )


def cover_water_run(
    surface: pygame.Surface, start: Position, end: Position, stroke_width: int
) -> None:
    """Repaint a line's in-water run with water (call under a band clip)."""

    if math.hypot(end[0] - start[0], end[1] - start[1]) <= 0:
        return
    # Extended past the band edges so a diagonal lane is covered right up to
    # the shore; the caller's clip rect trims it to the water exactly.
    a, b = _extended(start, end, stroke_width)
    width = stroke_width + _COVER_MARGIN
    pygame.draw.line(surface, RIVER_COLOR, _round(a), _round(b), width)
    # Round ends, so the pieces of a bent line's polyline leave no uncovered
    # wedge (and no halo fringe) where they meet.
    pygame.draw.circle(surface, RIVER_COLOR, _round(start), width // 2)
    pygame.draw.circle(surface, RIVER_COLOR, _round(end), width // 2)


def draw_water_rails(
    surface: pygame.Surface,
    start: Position,
    end: Position,
    color: tuple[int, int, int],
    phase: float = 0.0,
) -> None:
    """Draw a run's two dashed rails (call under a band clip). ``phase`` is the
    distance already travelled into the water along a bent line's polyline."""

    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 0:
        return
    nx, ny = -dy / length, dx / length
    for side in (-1.0, 1.0):
        offset = (nx * side * CROSSING_RAIL_OFFSET, ny * side * CROSSING_RAIL_OFFSET)
        _draw_dashed_rail(
            surface,
            (start[0] + offset[0], start[1] + offset[1]),
            (end[0] + offset[0], end[1] + offset[1]),
            color,
            phase,
        )


def _band_rect(band: Sequence[float]) -> pygame.Rect:
    left, top, right, bottom = band
    return pygame.Rect(
        round(left), round(top), round(right - left), round(bottom - top)
    )


def _water_runs(
    polyline: Sequence[Position], band: Sequence[float], line_color
) -> list[tuple[pygame.Rect, Position, Position, tuple[int, int, int], float]]:
    """The in-water pieces of one hop's polyline inside one band.

    Each piece carries how far into the water its line already is (``phase``), so
    the dashes stay continuous across a bend inside the water and restart where
    the line enters it afresh.
    """

    rect = _band_rect(band)
    runs = []
    travelled = 0.0
    continuing = False
    for start, end in zip(polyline, polyline[1:]):
        clipped = clip_to_band(start, end, band)
        if clipped is None:
            continuing = False
            continue
        if clipped[0] > 0.0:
            travelled = 0.0
        elif not continuing:
            travelled = 0.0
        run_start = _lerp(start, end, clipped[0])
        run_end = _lerp(start, end, clipped[1])
        runs.append((rect, run_start, run_end, line_color, travelled))
        travelled += math.dist(run_start, run_end)
        continuing = clipped[1] >= 1.0
    return runs


def draw_crossings(
    surface: pygame.Surface,
    map_definition,
    paths,
    layouts: Sequence[Any] | None = None,
    stroke_width: int | None = None,
) -> None:
    """Draw each line's water crossings as dashed double rails, ON TOP of the
    network. ``layouts`` (the drawn visual lanes, one per path) are used when
    given, otherwise each path's station centerline. A map with no rivers
    (CLASSIC) draws nothing (GM-09c)."""
    rivers = getattr(map_definition, "rivers", ()) or ()
    if not rivers:
        return
    if stroke_width is None:
        from .palette import LINE_STROKE_WIDTH

        stroke_width = LINE_STROKE_WIDTH
    paths = tuple(paths)
    sources = (
        [(path.color, _centerline_strokes(path)) for path in paths]
        if layouts is None
        else [(layout.color, _layout_strokes(layout)) for layout in layouts]
    )
    runs = []
    for color, hops in sources:
        line_color = display_color(tuple(int(channel) for channel in color))
        for polyline in hops:
            for band in rivers:
                runs.extend(_water_runs(polyline, band, line_color))
    # Two passes, each clipped to its water rect: every cover first, then every
    # rail, so a neighbouring lane's cover can never erase an earlier line's
    # rail and nothing spills onto dry land.
    previous_clip = surface.get_clip()
    try:
        for rect, start, end, _, _ in runs:
            surface.set_clip(rect.clip(previous_clip))
            cover_water_run(surface, start, end, int(stroke_width))
        for rect, start, end, line_color, phase in runs:
            surface.set_clip(rect.clip(previous_clip))
            draw_water_rails(surface, start, end, line_color, phase)
    finally:
        surface.set_clip(previous_clip)
