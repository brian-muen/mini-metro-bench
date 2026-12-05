"""Paint a station the Mini Metro way: overcrowding timer, hollow shape, queue.

Reads the station duck-typed (``shape``, ``position``, ``size``, ``passengers``)
and each passenger's own blink predicates; it never mutates gameplay state.
"""

from __future__ import annotations

import math
from typing import Any

import pygame

from .glyphs import draw_glyph, draw_outlined_glyph, glyph_extent
from .palette import (
    PASSENGER_GLYPH_GAP,
    PASSENGER_GLYPH_SCALE,
    PASSENGER_GLYPH_SPACING,
    PASSENGER_GLYPHS_PER_ROW,
    STATION_OUTLINE_WIDTH,
    TIMER_COLOR,
    TIMER_RADIUS_FACTOR,
    TIMER_START_FRACTION,
    TIMER_TRACK_COLOR,
)
from .theme import active

INTERCHANGE_RING_RADIUS_FACTOR = 1.45
INTERCHANGE_RING_WIDTH = 4


def overcrowding_fraction(passengers: Any, max_wait_time_ms: int | None) -> float:
    """Return the oldest waiting passenger's share of the overdue limit (0..1)."""

    if not max_wait_time_ms or max_wait_time_ms <= 0:
        return 0.0
    oldest = max((int(getattr(p, "wait_ms", 0)) for p in passengers), default=0)
    return max(0.0, min(1.0, oldest / max_wait_time_ms))


def _wedge_points(
    center: tuple[float, float], radius: float, fraction: float
) -> list[tuple[float, float]]:
    steps = max(2, math.ceil(72 * fraction))
    points = [center]
    for step in range(steps + 1):
        angle = -math.pi / 2 + 2 * math.pi * fraction * step / steps
        points.append(
            (
                center[0] + radius * math.cos(angle),
                center[1] + radius * math.sin(angle),
            )
        )
    return points


def draw_overcrowding_timer(
    surface: pygame.Surface,
    center: tuple[float, float],
    station_size: float,
    fraction: float,
    start_fraction: float = TIMER_START_FRACTION,
) -> None:
    """Draw the clockwise timer wedge once ``fraction`` reaches
    ``start_fraction``; it is a full disc when the timer has run out."""

    if fraction <= 0 or fraction < start_fraction:
        return
    radius = station_size * TIMER_RADIUS_FACTOR
    rounded = (round(center[0]), round(center[1]))
    pygame.draw.circle(surface, TIMER_TRACK_COLOR, rounded, round(radius))
    if fraction >= 1.0:
        pygame.draw.circle(surface, TIMER_COLOR, rounded, round(radius))
        return
    pygame.draw.polygon(surface, TIMER_COLOR, _wedge_points(center, radius, fraction))


def draw_station_timer(
    surface: pygame.Surface,
    station: Any,
    passenger_max_wait_time_ms: int | None = None,
    overcrowding_limit_ms: int | None = None,
) -> None:
    """Draw the station's one warning wedge.

    Under the overcrowding rule (``overcrowding_limit_ms`` given) it is driven
    by the station's real ``overcrowding_ms`` timer and shows as soon as the
    timer runs; under the legacy rule it follows the oldest rider's wait.
    """

    position = station.position
    center = (float(position.left), float(position.top))
    size = float(getattr(station, "size", glyph_extent(station.shape)))
    if overcrowding_limit_ms:
        fraction = max(
            0.0,
            min(
                1.0, int(getattr(station, "overcrowding_ms", 0)) / overcrowding_limit_ms
            ),
        )
        draw_overcrowding_timer(surface, center, size, fraction, start_fraction=0.0)
        return
    draw_overcrowding_timer(
        surface,
        center,
        size,
        overcrowding_fraction(
            tuple(getattr(station, "passengers", ())), passenger_max_wait_time_ms
        ),
    )


def passenger_visible(
    passenger: Any,
    current_time_ms: int | None,
    max_wait_time_ms: int | None,
    reduced_motion: bool,
) -> bool:
    """Mirror ``Passenger.draw``'s warning blink: overdue-window riders blink
    unless ``reduced_motion`` holds them steady."""

    if current_time_ms is None or max_wait_time_ms is None or reduced_motion:
        return True
    should_blink = getattr(passenger, "should_blink_for_wait", None)
    blink_visible = getattr(passenger, "is_warning_blink_visible", None)
    if not callable(should_blink) or not callable(blink_visible):
        return True
    return not should_blink(max_wait_time_ms) or bool(blink_visible(current_time_ms))


def queue_slot_center(
    station_center: tuple[float, float],
    station_size: float,
    passenger_extent: float,
    index: int,
) -> tuple[float, float]:
    """Centre of the ``index``-th waiting passenger glyph, right of the station."""

    glyph = 2 * passenger_extent * PASSENGER_GLYPH_SCALE
    step = glyph + PASSENGER_GLYPH_SPACING
    row, column = divmod(index, PASSENGER_GLYPHS_PER_ROW)
    return (
        station_center[0]
        + station_size
        + PASSENGER_GLYPH_GAP
        + glyph / 2
        + column * step,
        station_center[1] - station_size + glyph / 2 + row * step,
    )


def paint_station(
    surface: pygame.Surface,
    station: Any,
    *,
    current_time_ms: int | None = None,
    passenger_max_wait_time_ms: int | None = None,
    reduced_motion: bool = False,
    overcrowding_limit_ms: int | None = None,
) -> None:
    position = station.position
    center = (float(position.left), float(position.top))
    size = float(getattr(station, "size", glyph_extent(station.shape)))
    passengers = tuple(getattr(station, "passengers", ()))
    draw_station_timer(
        surface, station, passenger_max_wait_time_ms, overcrowding_limit_ms
    )
    if getattr(station, "is_interchange", False) is True:
        # Weekly Interchange upgrade: a ring around the station marks it.
        pygame.draw.circle(
            surface,
            active().ink,
            (round(center[0]), round(center[1])),
            round(size * INTERCHANGE_RING_RADIUS_FACTOR),
            INTERCHANGE_RING_WIDTH,
        )
    draw_outlined_glyph(
        surface,
        station.shape,
        center,
        fill=active().station_fill,
        outline=active().ink,
        width=STATION_OUTLINE_WIDTH,
    )
    for index, passenger in enumerate(passengers):
        if not passenger_visible(
            passenger, current_time_ms, passenger_max_wait_time_ms, reduced_motion
        ):
            continue
        shape = passenger.destination_shape
        draw_glyph(
            surface,
            shape,
            queue_slot_center(center, size, glyph_extent(shape), index),
            active().ink,
            rotation_degrees=0.0,
            scale=PASSENGER_GLYPH_SCALE,
        )
