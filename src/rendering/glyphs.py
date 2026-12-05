"""Shape glyph drawing shared by stations, waiting passengers, and riders.

A glyph reads only a shape's geometry (``points`` for polygons, ``radius`` for
circles) and never its ``color`` or hitbox state, so the Mini Metro palette is
applied at draw time without touching the gameplay shape objects.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Sequence

import pygame
from pygame import gfxdraw
from shapely.geometry.polygon import Polygon as ShapelyPolygon

from .palette import SPRITE_SUPERSAMPLE

Color = tuple[int, int, int]
Vertex = tuple[float, float]


def shape_geometry(shape: Any) -> tuple[Vertex, ...] | float | None:
    """Return a shape's local vertices, its circle radius, or None."""

    points = getattr(shape, "points", None)
    if points:
        return tuple((float(point.left), float(point.top)) for point in points)
    radius = getattr(shape, "radius", None)
    if isinstance(radius, (int, float)) and radius > 0:
        return float(radius)
    return None


def _transform(
    vertices: Sequence[Vertex],
    center: Vertex,
    degrees: float,
    scale: float,
) -> list[Vertex]:
    radians = math.radians(degrees)
    sine = math.sin(radians)
    cosine = math.cos(radians)
    return [
        (
            center[0] + scale * (cosine * x - sine * y),
            center[1] + scale * (sine * x + cosine * y),
        )
        for x, y in vertices
    ]


def _center(position: Any) -> Vertex:
    if isinstance(position, tuple):
        return (float(position[0]), float(position[1]))
    return (float(position.left), float(position.top))


def draw_glyph(
    surface: pygame.Surface,
    shape: Any,
    position: Any,
    color: Color,
    *,
    rotation_degrees: float | None = None,
    scale: float = 1.0,
) -> None:
    """Fill ``shape`` at ``position`` in ``color``, optionally rotated/scaled."""

    geometry = shape_geometry(shape)
    if geometry is None:
        return
    center = _center(position)
    if isinstance(geometry, float):
        pygame.draw.circle(
            surface,
            color,
            (round(center[0]), round(center[1])),
            max(1, round(geometry * scale)),
        )
        return
    degrees = (
        float(getattr(shape, "degrees", 0.0))
        if rotation_degrees is None
        else float(rotation_degrees)
    )
    points = _transform(geometry, center, degrees, scale)
    pygame.draw.polygon(surface, color, [(round(x), round(y)) for x, y in points])


def _inset(vertices: tuple[Vertex, ...], width: float) -> tuple[Vertex, ...]:
    """Return ``vertices`` offset inward by ``width`` with mitred corners."""

    inner = ShapelyPolygon(vertices).buffer(-width, join_style="mitre")
    if inner.is_empty or inner.geom_type != "Polygon":
        return ()
    return tuple((float(x), float(y)) for x, y in inner.exterior.coords[:-1])


# Sprites rasterize through ``pygame.gfxdraw`` (not ``pygame.draw``), so a test
# that patches ``pygame.draw`` can never leave a blank sprite in this cache.
@lru_cache(maxsize=64)
def _outlined_sprite(
    geometry: tuple[Vertex, ...] | float,
    degrees: float,
    fill: Color,
    outline: Color,
    width: int,
) -> tuple[pygame.Surface, Vertex]:
    scale = SPRITE_SUPERSAMPLE
    if isinstance(geometry, float):
        extent = geometry
    else:
        extent = max(math.hypot(x, y) for x, y in geometry)
    half = math.ceil(extent) + 2
    size = 2 * half
    canvas = pygame.Surface((size * scale, size * scale), pygame.SRCALPHA, 32)
    middle = (half * scale, half * scale)
    if isinstance(geometry, float):
        gfxdraw.filled_circle(canvas, *middle, round(geometry * scale), outline)
        inner_radius = round((geometry - width) * scale)
        if inner_radius > 0:
            gfxdraw.filled_circle(canvas, *middle, inner_radius, fill)
    else:
        outer = _transform(geometry, (0.0, 0.0), degrees, 1.0)
        inner = _inset(tuple(outer), float(width))
        for vertices, color in ((outer, outline), (inner, fill)):
            if len(vertices) >= 3:
                gfxdraw.filled_polygon(
                    canvas,
                    [
                        (round(middle[0] + x * scale), round(middle[1] + y * scale))
                        for x, y in vertices
                    ],
                    color,
                )
    sprite = pygame.transform.smoothscale(canvas, (size, size))
    return sprite, (float(half), float(half))


def draw_outlined_glyph(
    surface: pygame.Surface,
    shape: Any,
    position: Any,
    *,
    fill: Color,
    outline: Color,
    width: int,
) -> None:
    """Blit an antialiased hollow ``shape`` (inner outline keeps its footprint)."""

    geometry = shape_geometry(shape)
    if geometry is None:
        return
    degrees = float(getattr(shape, "degrees", 0.0) or 0.0)
    sprite, anchor = _outlined_sprite(geometry, degrees, fill, outline, int(width))
    center = _center(position)
    surface.blit(
        sprite,
        (round(center[0] - anchor[0]), round(center[1] - anchor[1])),
    )


def glyph_extent(shape: Any) -> float:
    """Half-width of a glyph's axis-aligned footprint in local units."""

    geometry = shape_geometry(shape)
    if geometry is None:
        return 0.0
    if isinstance(geometry, float):
        return geometry
    return max(abs(x) for x, _ in geometry)
