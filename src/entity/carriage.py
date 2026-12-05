"""Attached passenger-capacity body rendered as part of a Metro consist."""

from __future__ import annotations

from typing import Any, Iterable

import pygame
from shortuuid import uuid  # type: ignore

from config import (
    carriage_capacity,
    carriage_color,
    carriage_passengers_per_row,
    carriage_queue_outline_color,
    carriage_queue_outline_width,
    carriage_size,
    passenger_size,
)
from geometry.point import Point
from geometry.rect import Rect


class Carriage:
    """One live attached carriage; unassigned inventory has no entity object."""

    def __init__(self) -> None:
        self.id = f"Carriage-{uuid()}"
        self.size = carriage_size
        self._capacity = carriage_capacity
        self.shape = Rect(
            color=carriage_color,
            width=2 * self.size,
            height=self.size,
        )
        self.position = Point(0, 0)
        self.passengers_per_row = carriage_passengers_per_row

    @property
    def capacity(self) -> int:
        return self._capacity

    def __repr__(self) -> str:
        return self.id

    def draw(
        self,
        surface: pygame.surface.Surface,
        current_time_ms: int | None = None,
        passenger_max_wait_time_ms: int | None = None,
        display_position: Point | tuple[float, float] | None = None,
        rotation_degrees: float | None = None,
        *,
        passengers: Iterable[Any] = (),
        is_unassignment_queued: bool = False,
        reduced_motion: bool = False,
        line_color: tuple[int, int, int] | None = None,
    ) -> None:
        # Lazy import: rendering never imports entities, so no import cycle.
        from rendering.consist_painter import paint_body
        from rendering.station_painter import passenger_visible

        draw_position = self.position if display_position is None else display_position
        center = (
            draw_position
            if isinstance(draw_position, tuple)
            else draw_position.to_tuple()
        )
        draw_degrees = (
            getattr(self.shape, "degrees", 0.0)
            if rotation_degrees is None
            else rotation_degrees
        )
        paint_body(
            surface,
            center=center,
            heading_degrees=draw_degrees,
            width=2 * self.size,
            height=self.size,
            color=self.shape.color if line_color is None else line_color,
            capacity=self.capacity,
            per_row=self.passengers_per_row,
            rider_extent=passenger_size,
            passengers=passengers,
            is_rider_visible=lambda passenger: passenger_visible(
                passenger,
                current_time_ms,
                passenger_max_wait_time_ms,
                reduced_motion,
            ),
            queue_outline=(
                (carriage_queue_outline_color, carriage_queue_outline_width)
                if is_unassignment_queued
                else None
            ),
        )
