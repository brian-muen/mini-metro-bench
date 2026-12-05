"""Stations, waiting passengers and trains as fringed meshes (``rendering.gpu`` stage 2).

Every part (a station shape, its hollow inside, a passenger shape, a train body, a
timer wedge) is triangulated once about the origin and cached; a frame is a list of
``mesh.Placed`` (which cached mesh, where, turned and coloured how), which
``mesh.place_many`` transforms in one vectorised pass. Sizes, colours and the painter's order copy the software painters
(``station_painter``, ``consist_painter``) so both renderers draw the same picture.
Nothing here touches OpenGL; ``renderer`` uploads the result.
"""

from __future__ import annotations

import math
from functools import lru_cache, wraps
from typing import Any

import numpy as np

from rendering.consist_layout import consist_passenger_slices
from rendering.consist_painter import rider_slot_offsets
from rendering.glyphs import _inset, glyph_extent, shape_geometry
from rendering.gpu import mesh
from rendering.palette import (
    PASSENGER_GLYPH_SCALE,
    RIDER_COLOR,
    RIDER_GLYPH_SCALE,
    STATION_OUTLINE_WIDTH,
    TIMER_COLOR,
    TIMER_RADIUS_FACTOR,
    TIMER_START_FRACTION,
    TIMER_TRACK_COLOR,
    display_color,
)
from rendering.station_painter import (
    INTERCHANGE_RING_RADIUS_FACTOR,
    INTERCHANGE_RING_WIDTH,
    overcrowding_fraction,
    passenger_visible,
    queue_slot_center,
)
from rendering.theme import active

WHITE = (1.0, 1.0, 1.0, 1.0)
# A circle's facets stay within this many pixels of the true rim when it is drawn
# at up to ``CIRCLE_MAX_SCALE`` device pixels per local unit (a 1.5x passenger glyph
# on a Retina frame), so small glyphs get few segments and large discs more.
CIRCLE_TOLERANCE_PX = 0.15
CIRCLE_MAX_SCALE = 2.0
# A timer wedge is cached per 1/720 of a turn: under half a pixel at its rim.
WEDGE_STEPS = 720
Placed = mesh.Placed


def _local_mesh(maxsize: int):
    """Cache a builder of a white mesh about the origin, stored indexed."""

    def wrap(build):
        @lru_cache(maxsize=maxsize)
        @wraps(build)
        def cached(*args):
            built = build(*args)
            return built if isinstance(built, mesh.Indexed) else mesh.indexed(built)

        return cached

    return wrap


def circle_segments(radius: float) -> int:
    """Segments for a circle of ``radius``: the fewest (a multiple of 4, 16 to 96)
    whose facets stay within ``CIRCLE_TOLERANCE_PX`` of the rim."""

    drawn = max(radius * CIRCLE_MAX_SCALE, CIRCLE_TOLERANCE_PX * 2)
    needed = math.pi / math.acos(1 - CIRCLE_TOLERANCE_PX / drawn)
    return max(16, min(96, 4 * math.ceil(needed / 4)))


def rgba(color, alpha: float = 1.0) -> mesh.Colour:
    r, g, b = color[:3]
    return (r / 255.0, g / 255.0, b / 255.0, alpha)


@_local_mesh(maxsize=256)
def _solid(geometry: tuple | float, degrees: float = 0.0) -> mesh.Indexed:
    """A white filled glyph about the origin (vertices, or a circle's radius)."""

    if isinstance(geometry, float):
        return mesh.fill_fan(
            mesh.circle_points((0.0, 0.0), geometry, circle_segments(geometry)), WHITE
        )
    turned = _turn(geometry, degrees)
    return mesh.fill_polygon(turned, WHITE)


@_local_mesh(maxsize=256)
def _hollow_inside(
    geometry: tuple | float, degrees: float, width: float
) -> mesh.Indexed:
    """The inside of a hollow station: the glyph inset by its outline ``width``."""

    if isinstance(geometry, float):
        if geometry - width <= 0:
            return np.zeros((0, mesh.FLOATS), dtype="f4")
        return _solid(geometry - width)
    inner = _inset(tuple(_turn(geometry, degrees)), width)
    if len(inner) < 3:
        return np.zeros((0, mesh.FLOATS), dtype="f4")
    return mesh.fill_polygon(inner, WHITE)


@_local_mesh(maxsize=1024)
def _wedge(radius: float, step: int) -> mesh.Indexed:
    """A white wedge about its apex, ``step`` / ``WEDGE_STEPS`` of a turn clockwise
    from the top, its arc cut in ``ceil(72 * share)`` as ``_wedge_points`` does."""

    share = step / WEDGE_STEPS
    steps = max(2, math.ceil(72 * share))
    arc = [
        (
            radius * math.cos(-math.pi / 2 + 2 * math.pi * share * k / steps),
            radius * math.sin(-math.pi / 2 + 2 * math.pi * share * k / steps),
        )
        for k in range(steps + 1)
    ]
    return mesh.fill_fan([(0.0, 0.0), *arc], WHITE)


@_local_mesh(maxsize=64)
def _ring(radius: float, width: float) -> mesh.Indexed:
    """A white ``width``-wide ring centred on ``radius`` about the origin."""

    return mesh.stroke_polyline(
        mesh.circle_points((0.0, 0.0), radius, circle_segments(radius)),
        width,
        WHITE,
        closed=True,
    )


def _corners(width: float, height: float) -> list[mesh.Point]:
    return [
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ]


@_local_mesh(maxsize=64)
def _block(width: float, height: float) -> mesh.Indexed:
    return mesh.fill_fan(_corners(width, height), WHITE)


@_local_mesh(maxsize=64)
def _block_outline(width: float, height: float, line: float) -> mesh.Indexed:
    return mesh.stroke_polyline(_corners(width, height), line, WHITE, closed=True)


def _turn(vertices, degrees: float) -> list[mesh.Point]:
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    return [(cosine * x - sine * y, sine * x + cosine * y) for x, y in vertices]


def _extent(geometry: tuple | float) -> float:
    """``glyph_extent`` from geometry already read (it reads the shape again)."""

    if isinstance(geometry, float):
        return geometry
    return max(abs(x) for x, _ in geometry)


def _centre(position: Any) -> mesh.Point:
    if isinstance(position, tuple):
        return (float(position[0]), float(position[1]))
    return (float(position.left), float(position.top))


def timer_mesh(centre: mesh.Point, station_size: float, fraction: float) -> list:
    """The overcrowding timer: a track disc and a clockwise wedge from the top,
    a full disc once ``fraction`` reaches 1 (as ``draw_overcrowding_timer``)."""

    if fraction <= 0:
        return []
    radius = float(station_size * TIMER_RADIUS_FACTOR)
    disc = _solid(radius)
    parts = [Placed(disc, centre, rgba(TIMER_TRACK_COLOR))]
    step = round(fraction * WEDGE_STEPS)
    if step >= WEDGE_STEPS:
        parts.append(Placed(disc, centre, rgba(TIMER_COLOR)))
    elif step > 0:
        parts.append(Placed(_wedge(radius, step), centre, rgba(TIMER_COLOR)))
    return parts


def _timer_fraction(station, max_wait_ms, overcrowding_limit_ms) -> float:
    """The wedge's share, or 0 when it is not shown (``draw_station_timer``)."""

    if overcrowding_limit_ms:
        held = int(getattr(station, "overcrowding_ms", 0))
        return max(0.0, min(1.0, held / overcrowding_limit_ms))
    fraction = overcrowding_fraction(
        tuple(getattr(station, "passengers", ())), max_wait_ms
    )
    return fraction if fraction >= TIMER_START_FRACTION else 0.0


def station_mesh(
    station: Any,
    *,
    current_time_ms: int | None,
    max_wait_ms: int | None,
    overcrowding_limit_ms: int | None,
    reduced_motion: bool,
) -> list:
    """One station in the software painter's order: timer, interchange ring,
    hollow shape, then its queue of passengers."""

    centre = _centre(station.position)
    size = float(getattr(station, "size", glyph_extent(station.shape)))
    timer = timer_mesh(
        centre, size, _timer_fraction(station, max_wait_ms, overcrowding_limit_ms)
    )
    blink = getattr(station, "is_unlock_blink_visible", None)
    if (
        current_time_ms is not None
        and callable(blink)
        and not blink(current_time_ms)
        and not reduced_motion
    ):
        # An unlock blink hides the station; only the overcrowding wedge stays.
        return timer if overcrowding_limit_ms else []
    theme = active()
    parts = timer
    if getattr(station, "is_interchange", False) is True:
        # pygame's ``circle(width=w)`` paints inward from the radius.
        radius = size * INTERCHANGE_RING_RADIUS_FACTOR - INTERCHANGE_RING_WIDTH / 2
        ring = _ring(float(radius), float(INTERCHANGE_RING_WIDTH))
        parts.append(Placed(ring, centre, rgba(theme.ink)))
    geometry = shape_geometry(station.shape)
    if geometry is not None:
        degrees = float(getattr(station.shape, "degrees", 0.0) or 0.0)
        parts.append(Placed(_solid(geometry, degrees), centre, rgba(theme.ink)))
        inside = _hollow_inside(geometry, degrees, float(STATION_OUTLINE_WIDTH))
        parts.append(Placed(inside, centre, rgba(theme.station_fill)))
    ink = rgba(theme.ink)
    for index, passenger in enumerate(getattr(station, "passengers", ())):
        if not passenger_visible(
            passenger, current_time_ms, max_wait_ms, reduced_motion
        ):
            continue
        shape = passenger.destination_shape
        glyph = shape_geometry(shape)
        if glyph is None:
            continue
        slot = queue_slot_center(centre, size, _extent(glyph), index)
        parts.append(Placed(_solid(glyph), slot, ink, scale=PASSENGER_GLYPH_SCALE))
    return parts


def body_mesh(
    *,
    centre: mesh.Point,
    heading_degrees: float,
    width: float,
    height: float,
    color,
    capacity: int,
    per_row: int,
    rider_extent: float,
    riders: tuple,
    is_rider_visible: Any,
    queue_outline: tuple | None = None,
) -> list:
    """One locomotive or carriage: a line-coloured block with white riders on it
    (``consist_painter.paint_body``), outlined beneath when queued for removal."""

    width, height = float(width), float(height)
    parts = []
    if queue_outline is not None:
        outline_color, outline_width = queue_outline
        outline = _block_outline(width, height, float(outline_width))
        parts.append(Placed(outline, centre, rgba(outline_color), heading_degrees))
    block = _block(width, height)
    parts.append(Placed(block, centre, rgba(display_color(color)), heading_degrees))
    offsets = rider_slot_offsets(
        width, height, capacity, per_row, rider_extent, len(riders)
    )
    white = rgba(RIDER_COLOR)
    for passenger, offset in zip(riders, offsets):
        if not is_rider_visible(passenger):
            continue
        shape = passenger.destination_shape
        glyph = shape_geometry(shape)
        if glyph is None:
            continue
        scale = RIDER_GLYPH_SCALE * rider_extent / max(1e-9, _extent(glyph))
        ((x, y),) = _turn([offset], heading_degrees)
        parts.append(
            Placed(
                _solid(glyph),
                (centre[0] + x, centre[1] + y),
                white,
                heading_degrees,
                min(scale, RIDER_GLYPH_SCALE),
            )
        )
    return parts


def consist_mesh(
    metro: Any,
    poses: tuple,
    *,
    current_time_ms: int | None,
    max_wait_ms: int | None,
    reduced_motion: bool,
) -> list:
    """A train and its carriages, each body at its own pose (head first)."""

    import config

    queued = bool(getattr(metro, "is_unassignment_queued", False))
    line_color = getattr(getattr(metro, "shape", None), "color", None)
    parts = []
    for (body, riders), pose in zip(consist_passenger_slices(metro), poses):
        is_head = body is metro
        if is_head:
            capacity = int(getattr(metro, "_base_capacity", metro.capacity))
            outline = (
                config.metro_queue_outline_color,
                config.metro_queue_outline_width,
            )
        else:
            capacity = int(body.capacity)
            outline = (
                config.carriage_queue_outline_color,
                config.carriage_queue_outline_width,
            )
        parts.extend(
            body_mesh(
                centre=_centre(pose.position),
                heading_degrees=float(pose.heading_degrees),
                width=2 * body.size,
                height=body.size,
                color=line_color if line_color is not None else body.shape.color,
                capacity=capacity,
                per_row=body.passengers_per_row,
                rider_extent=config.passenger_size,
                riders=tuple(riders),
                is_rider_visible=lambda p: passenger_visible(
                    p, current_time_ms, max_wait_ms, reduced_motion
                ),
                queue_outline=outline if queued else None,
            )
        )
    return parts


def world_entities(
    host: Any,
    layouts: dict,
    interpolator: Any,
    alpha: float = 1.0,
    reduced_motion: bool = False,
) -> mesh.Indexed:
    """Every station (with its queue), then every train, in ``world_layer``'s order
    and with its warning rules; ``layouts`` maps a path id to its visual path."""

    current_time_ms = int(getattr(host, "time_ms", 0))
    overcrowding = getattr(host, "game_over_rule", None) == "overcrowding"
    max_wait_ms = (
        None if overcrowding else getattr(host, "passenger_max_wait_time_ms", None)
    )
    limit_ms = (
        getattr(host, "station_overcrowding_limit_ms", None) if overcrowding else None
    )
    parts: list = []
    for station in getattr(host, "stations", ()):
        parts.extend(
            station_mesh(
                station,
                current_time_ms=current_time_ms,
                max_wait_ms=max_wait_ms,
                overcrowding_limit_ms=limit_ms,
                reduced_motion=reduced_motion,
            )
        )
    paths = {str(getattr(p, "id", id(p))): p for p in getattr(host, "paths", ())}
    for metro in getattr(host, "metros", ()):
        path_id = str(getattr(metro, "path_id", ""))
        path, layout = paths.get(path_id), layouts.get(path_id)
        if path is None or layout is None:
            # No line to project onto: the head alone where the simulation put it.
            from types import SimpleNamespace

            poses = (
                SimpleNamespace(
                    position=_centre(metro.position),
                    heading_degrees=float(getattr(metro.shape, "degrees", 0.0) or 0.0),
                ),
            )
        else:
            poses = (
                interpolator.pose_for(path, metro, layout, alpha),
                *interpolator.poses_for_consist(path, metro, layout, alpha),
            )
        parts.extend(
            consist_mesh(
                metro,
                poses,
                current_time_ms=current_time_ms,
                max_wait_ms=max_wait_ms,
                reduced_motion=reduced_motion,
            )
        )
    return mesh.place_many(parts)
