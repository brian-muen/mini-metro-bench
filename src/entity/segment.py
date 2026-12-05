from __future__ import annotations

from abc import ABC

import pygame
from shortuuid import uuid  # type: ignore

from entity.station import Station
from geometry.line import Line
from geometry.point import Point
from line_geometry import distance_from_start, point_at_distance, polyline_length
from type import Color


class Segment(ABC):
    def __init__(self, color: Color) -> None:
        self.id = f"Segment-{uuid()}"
        self.color = color
        self.start_station: Station | None = None
        self.end_station: Station | None = None
        self.segment_start: Point
        self.segment_end: Point
        self.line: Line

    @property
    def polyline(self) -> tuple[Point, ...]:
        """The driven and drawn shape: ``segment_start`` .. ``segment_end``.

        Two points unless an octilinear hop bends, in which case the interior
        points trace the rounded bend.
        """

        bent = getattr(self, "_polyline", None)
        if bent is not None:
            return bent
        return (self.segment_start, self.segment_end)

    @property
    def is_bent(self) -> bool:
        return len(self.polyline) > 2

    def progress_of(self, position: Point) -> float:
        """Fraction (0..1) of the way along the segment's shape."""

        points = [point.to_tuple() for point in self.polyline]
        total = polyline_length(points)
        if total <= 0:
            return 0.0
        return max(
            0.0, min(1.0, distance_from_start(points, position.to_tuple()) / total)
        )

    def point_at_progress(self, progress: float) -> Point:
        points = [point.to_tuple() for point in self.polyline]
        left, top = point_at_distance(points, progress * polyline_length(points))
        return Point(left, top)

    def __eq__(self, other: Segment) -> bool:
        return self.id == other.id

    def draw(self, surface: pygame.surface.Surface) -> None:
        self.line.draw(surface)
