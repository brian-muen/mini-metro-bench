"""Paint one locomotive or carriage body: a line-coloured block with riders
drawn as small white shapes on it, as in Mini Metro."""

from __future__ import annotations

import math
from typing import Any, Iterable

import pygame

from .glyphs import draw_glyph, glyph_extent
from .palette import RIDER_COLOR, RIDER_GLYPH_SCALE, display_color

Color = tuple[int, int, int]


def _rotated_rect(
    center: tuple[float, float], width: float, height: float, degrees: float
) -> list[tuple[float, float]]:
    radians = math.radians(degrees)
    sine = math.sin(radians)
    cosine = math.cos(radians)
    corners = (
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    )
    return [
        (center[0] + cosine * x - sine * y, center[1] + sine * x + cosine * y)
        for x, y in corners
    ]


def rider_slot_offsets(
    width: float,
    height: float,
    capacity: int,
    per_row: int,
    rider_extent: float,
    count: int,
) -> list[tuple[float, float]]:
    """Body-local centres of the first ``count`` riders in fill order, on the
    legacy grid sized by ``capacity`` (overflow continues the grid's rows)."""

    columns = max(1, int(per_row))
    rows = max(1, math.ceil(max(0, int(capacity)) / columns))
    diameter = 2 * rider_extent
    x_gap = (width - columns * diameter) / (columns + 1)
    y_gap = (height - rows * diameter) / (rows + 1)
    x_start = -width / 2 + x_gap + rider_extent
    y_start = -height / 2 + y_gap + rider_extent
    return [
        (
            x_start + (index % columns) * (diameter + x_gap),
            y_start + (index // columns) * (diameter + y_gap),
        )
        for index in range(max(0, int(count)))
    ]


def paint_body(
    surface: pygame.Surface,
    *,
    center: tuple[float, float],
    heading_degrees: float,
    width: float,
    height: float,
    color: Color,
    capacity: int,
    per_row: int,
    rider_extent: float,
    passengers: Iterable[Any],
    is_rider_visible: Any,
    queue_outline: tuple[Color, int] | None = None,
) -> None:
    """Fill the rotated body in ``color`` and draw visible riders in white."""

    color = display_color(color)
    corners = _rotated_rect(center, width, height, heading_degrees)
    rounded = [(round(x), round(y)) for x, y in corners]
    if queue_outline is not None:
        outline_color, outline_width = queue_outline
        pygame.draw.polygon(surface, outline_color, rounded, outline_width)
    pygame.draw.polygon(surface, color, rounded)
    pygame.draw.aalines(surface, color, True, corners)

    riders = tuple(passengers)
    offsets = rider_slot_offsets(
        width, height, capacity, per_row, rider_extent, len(riders)
    )
    radians = math.radians(heading_degrees)
    sine = math.sin(radians)
    cosine = math.cos(radians)
    for passenger, (x, y) in zip(riders, offsets):
        if not is_rider_visible(passenger):
            continue
        shape = passenger.destination_shape
        scale = RIDER_GLYPH_SCALE * rider_extent / max(1e-9, glyph_extent(shape))
        draw_glyph(
            surface,
            shape,
            (
                center[0] + round(cosine * x - sine * y),
                center[1] + round(sine * x + cosine * y),
            ),
            RIDER_COLOR,
            rotation_degrees=heading_degrees,
            scale=min(scale, RIDER_GLYPH_SCALE),
        )
