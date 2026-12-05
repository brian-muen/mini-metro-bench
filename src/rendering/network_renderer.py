"""Cached, antialiased software rendering for immutable network layouts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import pygame

from .layout import (
    Position,
    VisualPath,
    build_preview_visual_path,
    build_visual_path,
    centered_path_orders,
)
from .palette import display_color
from .pass_through import HOLLOW, hollow_spans

RGBA = tuple[int, int, int, int]
INVALID_PREVIEW_COLOR = (215, 45, 45)


def _default_lane_spacing() -> float:
    from config import path_order_shift

    return path_order_shift


def _default_stroke_width() -> int:
    # Render-only: the simulation's ``config.path_width`` stays the geometry
    # contract that path validation checks; only the drawn stroke is thicker.
    from .palette import LINE_STROKE_WIDTH

    return LINE_STROKE_WIDTH


def _default_terminal_stub() -> float:
    from .palette import LINE_TERMINAL_STUB

    return LINE_TERMINAL_STUB


def _default_terminal_bar() -> float:
    from .palette import LINE_TERMINAL_BAR

    return LINE_TERMINAL_BAR


def _default_halo_color() -> RGBA:
    from config import screen_color

    return (*screen_color, 255)


@dataclass(frozen=True, slots=True)
class NetworkStyle:
    """All values that affect static network pixels and layout."""

    lane_spacing: float = field(default_factory=_default_lane_spacing)
    stroke_width: int = field(default_factory=_default_stroke_width)
    halo_width: int = field(default_factory=lambda: _default_stroke_width() + 6)
    halo_color: RGBA = field(default_factory=_default_halo_color)
    supersample: int = 2
    # T-shaped terminal handle past each open line end; 0 disables it.
    terminal_stub: float = field(default_factory=_default_terminal_stub)
    terminal_bar: float = field(default_factory=_default_terminal_bar)

    def __post_init__(self) -> None:
        if self.lane_spacing < 0:
            raise ValueError("lane spacing cannot be negative")
        if self.stroke_width <= 0:
            raise ValueError("stroke width must be positive")
        if self.halo_width < self.stroke_width:
            raise ValueError("halo width cannot be narrower than the stroke")
        if self.supersample < 2:
            raise ValueError("supersample must be at least 2")
        if len(self.halo_color) != 4:
            raise ValueError("halo color must be RGBA")
        if self.terminal_stub < 0 or self.terminal_bar < 0:
            raise ValueError("terminal handle sizes cannot be negative")

    @property
    def terminal_reach(self) -> float:
        """How far a terminal handle can extend past a line's end point."""

        if self.terminal_stub <= 0:
            return 0.0
        return math.hypot(self.terminal_stub, self.terminal_bar / 2)


def _position_signature(value: Any) -> Position:
    return (float(value.left), float(value.top))


def _station_signature(station: Any | None) -> tuple[Any, ...] | None:
    if station is None:
        return None
    return (
        str(getattr(station, "id", id(station))),
        _position_signature(station.position),
    )


def _segment_signature(segment: Any) -> tuple[Any, ...]:
    return (
        type(segment).__qualname__,
        _position_signature(segment.segment_start),
        _position_signature(segment.segment_end),
        _station_signature(getattr(segment, "start_station", None)),
        _station_signature(getattr(segment, "end_station", None)),
    )


def _path_signature(path: Any, order: float) -> tuple[Any, ...]:
    """Capture every route value that can affect cached network pixels."""

    return (
        str(getattr(path, "id", id(path))),
        tuple(int(channel) for channel in path.color),
        bool(getattr(path, "is_looped", False)),
        str(getattr(path, "line_geometry", "straight")),
        float(order),
        tuple(_station_signature(station) for station in getattr(path, "stations", ())),
        tuple(_segment_signature(segment) for segment in getattr(path, "segments", ())),
    )


def _scaled_point(point: Position, scale: int) -> tuple[int, int]:
    return (round(point[0] * scale), round(point[1] * scale))


def _draw_round_stroke(
    surface: pygame.Surface,
    start: Position,
    end: Position,
    color: tuple[int, ...],
    width: int,
    scale: int,
) -> None:
    scaled_start = _scaled_point(start, scale)
    scaled_end = _scaled_point(end, scale)
    scaled_width = max(1, round(width * scale))
    radius = max(1, math.ceil(scaled_width / 2))
    pygame.draw.line(surface, color, scaled_start, scaled_end, scaled_width)
    pygame.draw.circle(surface, color, scaled_start, radius)
    pygame.draw.circle(surface, color, scaled_end, radius)


def terminal_handles(
    layout: VisualPath, style: NetworkStyle
) -> tuple[tuple[Position, Position, Position, Position], ...]:
    """Return ``(end, stub_tip, bar_a, bar_b)`` for each open end of ``layout``.

    The stub continues the end leg's direction outward (the first or last leg of
    the end segment's polyline, so a bent end hop is oriented along its final
    straight run); the bar crosses the stub tip at right angles, like Mini
    Metro's line-end handle.
    """

    if layout.is_looped or style.terminal_stub <= 0 or not layout.segments:
        return ()
    handles = []
    first, last = layout.segments[0].polyline, layout.segments[-1].polyline
    ends = ((first[0], first[1]), (last[-1], last[-2]))
    for end, inner in ends:
        dx, dy = end[0] - inner[0], end[1] - inner[1]
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        ux, uy = dx / length, dy / length
        tip = (end[0] + ux * style.terminal_stub, end[1] + uy * style.terminal_stub)
        half = style.terminal_bar / 2
        handles.append(
            (
                end,
                tip,
                (tip[0] - uy * half, tip[1] + ux * half),
                (tip[0] + uy * half, tip[1] - ux * half),
            )
        )
    return tuple(handles)


def _layout_strokes(
    layout: VisualPath, style: NetworkStyle
) -> tuple[tuple[Position, ...], ...]:
    """Every polyline of one line: its hops, then the terminal handle strokes."""

    strokes: list[tuple[Position, ...]] = [
        tuple(segment.polyline) for segment in layout.segments
    ]
    for end, tip, bar_a, bar_b in terminal_handles(layout, style):
        strokes.append((end, tip))
        strokes.append((bar_a, bar_b))
    return tuple(strokes)


def _draw_round_polyline(
    surface: pygame.Surface,
    points: Sequence[Position],
    color: tuple[int, ...],
    width: int,
    scale: int,
) -> None:
    """Stroke a polyline with a round cap at every vertex (rounded bends)."""

    for first, second in zip(points, points[1:]):
        _draw_round_stroke(surface, first, second, color, width, scale)


def _clear_hollows(
    surface: pygame.Surface,
    layout: VisualPath,
    stations: tuple[tuple[str, Position], ...],
    style: NetworkStyle,
    local: Any,
) -> None:
    """Open the middle of each stretch running over a station the hop does not stop
    at (``pass_through``): those pixels go transparent, so what is under shows."""

    scale = style.supersample
    width = max(1, round(style.stroke_width * HOLLOW * scale))
    for segment in layout.segments:
        if segment.kind != "path":
            continue
        own = (segment.start_station_id, segment.end_station_id)
        for station_id, centre in stations:
            if station_id in own:
                continue
            for span in hollow_spans(segment.polyline, centre):
                points = [_scaled_point(local(point), scale) for point in span]
                pygame.draw.lines(surface, (0, 0, 0, 0), False, points, width)


def _render_layouts_surface(
    size: tuple[int, int],
    layouts: tuple[VisualPath, ...],
    style: NetworkStyle,
    origin: tuple[int, int] = (0, 0),
    stations: tuple[tuple[str, Position], ...] = (),
) -> pygame.Surface:
    scale = style.supersample
    high_resolution = pygame.Surface(
        (size[0] * scale, size[1] * scale), pygame.SRCALPHA, 32
    )

    def local(point: Position) -> Position:
        return (point[0] - origin[0], point[1] - origin[1])

    strokes = tuple(_layout_strokes(layout, style) for layout in layouts)
    for layout_strokes in strokes:
        for stroke in layout_strokes:
            _draw_round_polyline(
                high_resolution,
                [local(point) for point in stroke],
                style.halo_color,
                style.halo_width,
                scale,
            )
    for layout, layout_strokes in zip(layouts, strokes):
        color = (*display_color(layout.color), 255)
        for stroke in layout_strokes:
            _draw_round_polyline(
                high_resolution,
                [local(point) for point in stroke],
                color,
                style.stroke_width,
                scale,
            )
        _clear_hollows(high_resolution, layout, stations, style, local)
    return pygame.transform.smoothscale(high_resolution, size)


def _layout_bounds(
    size: tuple[int, int], layout: VisualPath, style: NetworkStyle
) -> tuple[int, int, int, int] | None:
    points = tuple(point for segment in layout.segments for point in segment.polyline)
    if not points:
        return None
    margin = math.ceil(style.halo_width / 2 + style.terminal_reach) + 2
    left = max(0, math.floor(min(point[0] for point in points) - margin))
    top = max(0, math.floor(min(point[1] for point in points) - margin))
    right = min(size[0], math.ceil(max(point[0] for point in points) + margin))
    bottom = min(size[1], math.ceil(max(point[1] for point in points) + margin))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def _draw_dynamic_segment(
    surface: pygame.Surface,
    start: Position,
    end: Position,
    color: tuple[int, int, int],
    style: NetworkStyle,
    points: Sequence[Position] = (),
) -> None:
    """Draw one antialiased segment through a small clipped scratch surface.

    ``points`` is the optional bent polyline from ``start`` to ``end``.
    """

    shape = tuple(points) or (start, end)
    margin = math.ceil(style.halo_width / 2) + 2
    left = max(0, math.floor(min(p[0] for p in shape) - margin))
    top = max(0, math.floor(min(p[1] for p in shape) - margin))
    right = min(surface.get_width(), math.ceil(max(p[0] for p in shape) + margin))
    bottom = min(surface.get_height(), math.ceil(max(p[1] for p in shape) + margin))
    if right <= left or bottom <= top:
        return

    width, height = right - left, bottom - top
    scale = style.supersample
    scratch = pygame.Surface((width * scale, height * scale), pygame.SRCALPHA, 32)
    local_shape = [(p[0] - left, p[1] - top) for p in shape]
    _draw_round_polyline(
        scratch, local_shape, style.halo_color, style.halo_width, scale
    )
    _draw_round_polyline(
        scratch, local_shape, (*display_color(color), 255), style.stroke_width, scale
    )
    surface.blit(pygame.transform.smoothscale(scratch, (width, height)), (left, top))


def _rubber_band_points(
    path: Any, start: Position, end: Position
) -> tuple[Position, ...]:
    """The octilinear shape of the rubber band from the last station to the cursor."""

    geometry = getattr(path, "line_geometry", "straight")
    if geometry == "straight":
        return ()
    from line_shapes import lane

    return lane(geometry, start, end, 0.0)


class NetworkRenderer:
    """Render static routes and transient previews from bounded caches."""

    def __init__(self, style: NetworkStyle | None = None) -> None:
        self.style = style or NetworkStyle()
        self._cache_key: tuple[Any, ...] | None = None
        self._cache_surface: pygame.Surface | None = None
        self._cache_origin = (0, 0)
        self._cache_layouts: tuple[VisualPath, ...] = ()
        self.cache_rebuild_count = 0
        self._preview_cache_key: tuple[Any, ...] | None = None
        self._preview_cache_surface: pygame.Surface | None = None
        self._preview_cache_layout: VisualPath | None = None
        self._preview_cache_origin = (0, 0)
        self.preview_cache_rebuild_count = 0

    @property
    def cache_entry_count(self) -> int:
        return int(self._cache_surface is not None)

    @property
    def preview_cache_entry_count(self) -> int:
        return int(self._preview_cache_surface is not None)

    def clear_cache(self) -> None:
        self._cache_key = None
        self._cache_surface = None
        self._cache_origin = (0, 0)
        self._cache_layouts = ()
        self.clear_preview_cache()

    def clear_preview_cache(self) -> None:
        self._preview_cache_key = None
        self._preview_cache_surface = None
        self._preview_cache_layout = None
        self._preview_cache_origin = (0, 0)

    def draw(
        self,
        surface: pygame.Surface,
        paths: Sequence[Any],
        orders: Sequence[float] | None = None,
        stations: Sequence[Any] = (),
    ) -> tuple[VisualPath, ...]:
        """Draw routes and return the layouts used for metro projection.

        ``stations`` lets a line be drawn hollow where it runs over one it does not
        stop at (``pass_through``)."""

        path_values = tuple(paths)
        order_values = (
            centered_path_orders(len(path_values))
            if orders is None
            else tuple(float(order) for order in orders)
        )
        if len(order_values) != len(path_values):
            raise ValueError("orders must contain one value per path")

        size = surface.get_size()
        station_marks = tuple(
            (str(station.id), _position_signature(station.position))
            for station in stations
        )
        key = (
            size,
            self.style,
            station_marks,
            tuple(
                _path_signature(path, order)
                for path, order in zip(path_values, order_values)
            ),
        )
        if key != self._cache_key:
            self._cache_layouts = tuple(
                build_visual_path(path, order, self.style.lane_spacing)
                for path, order in zip(path_values, order_values)
            )
            # Cache only the box the lines occupy: blending a mostly transparent
            # surface the size of the world cost more than the rest of a frame.
            boxes = [
                box
                for layout in self._cache_layouts
                if layout.segments
                for box in (_layout_bounds(size, layout, self.style),)
                if box is not None
            ]
            self._cache_surface = None
            if boxes:
                left = min(box[0] for box in boxes)
                top = min(box[1] for box in boxes)
                right = max(box[2] for box in boxes)
                bottom = max(box[3] for box in boxes)
                self._cache_surface = _render_layouts_surface(
                    (right - left, bottom - top),
                    self._cache_layouts,
                    self.style,
                    origin=(left, top),
                    stations=station_marks,
                )
                self._cache_origin = (left, top)
            self._cache_key = key
            self.cache_rebuild_count += 1

        if self._cache_surface is not None:
            surface.blit(self._cache_surface, self._cache_origin)
        for path in path_values:
            temp_point = getattr(path, "temp_point", None)
            stations = tuple(getattr(path, "stations", ()))
            if temp_point is None or not stations:
                continue
            rubber_start = _position_signature(stations[-1].position)
            rubber_end = _position_signature(temp_point)
            _draw_dynamic_segment(
                surface,
                rubber_start,
                rubber_end,
                tuple(int(channel) for channel in path.color),
                self.style,
                _rubber_band_points(path, rubber_start, rubber_end),
            )
        return self._cache_layouts

    def draw_preview(
        self,
        surface: pygame.Surface,
        *,
        path_id: str,
        color: Sequence[int],
        stations: Sequence[Any],
        order: float,
        loop: bool,
        temp_point: Any | None,
        invalid: bool,
        temp_insertion_index: int | None = None,
        line_geometry: str = "straight",
    ) -> VisualPath | None:
        """Draw one off-live route preview without retaining gameplay objects."""

        preview = build_preview_visual_path(
            path_id=str(path_id),
            color=INVALID_PREVIEW_COLOR if invalid else color,
            stations=stations,
            order=float(order),
            lane_spacing=self.style.lane_spacing,
            loop=bool(loop),
            temp_point=temp_point,
            temp_insertion_index=temp_insertion_index,
            line_geometry=line_geometry,
        )
        if not preview.segments:
            return None
        key = (surface.get_size(), self.style, preview)
        if key != self._preview_cache_key:
            bounds = _layout_bounds(surface.get_size(), preview, self.style)
            if bounds is None:
                return preview
            left, top, right, bottom = bounds
            self._preview_cache_layout = preview
            self._preview_cache_surface = _render_layouts_surface(
                (right - left, bottom - top),
                (preview,),
                self.style,
                origin=(left, top),
            )
            self._preview_cache_origin = (left, top)
            self._preview_cache_key = key
            self.preview_cache_rebuild_count += 1
        assert self._preview_cache_surface is not None
        surface.blit(self._preview_cache_surface, self._preview_cache_origin)
        return self._preview_cache_layout
