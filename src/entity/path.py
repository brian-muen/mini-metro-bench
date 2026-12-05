import math
from typing import Callable, List

import pygame
from shortuuid import uuid  # type: ignore

import accel
from config import path_order_shift, path_width
from entity.metro import Metro
from entity.padding_segment import PaddingSegment
from entity.path_segment import PathSegment
from entity.segment import Segment
from entity.station import Station
from geometry.point import Point
from geometry.utils import direction, distance
from line_geometry import lane_metrics
from line_shapes import is_bent, lane
from type import Color

_lane_kernel = accel.load("lane")
_POINT_TO_TUPLE = Point.to_tuple
_POINT_TO_TUPLE_CODE = _POINT_TO_TUPLE.__code__


# One bent lane per polyline object, reused while every vertex still has the
# coordinates it was built from. A moved vertex misses and is rebuilt. The
# entry holds the polyline so a recycled id cannot return another hop's lane.
_BENT_LANES: dict[
    int, tuple[tuple[Point, ...], tuple[tuple[float, float], ...], object]
] = {}
_BENT_LANE_CAP = 4096


def _coordinates_match(
    polyline: tuple[Point, ...], points: tuple[tuple[float, float], ...]
) -> bool:
    if len(polyline) != len(points):
        return False
    for point, (left, top) in zip(polyline, points):
        if point.left != left or point.top != top:
            return False
    return True


def _bent_lane(polyline: tuple[Point, ...]):
    """``(point tuples, LaneMetrics)`` for ``polyline``, rebuilt when a vertex moves."""

    found = _BENT_LANES.get(id(polyline))
    if (
        found is not None
        and found[0] is polyline
        and _coordinates_match(polyline, found[1])
    ):
        return found[1], found[2]
    points = _point_tuples(polyline)
    metrics = lane_metrics(points)
    if len(_BENT_LANES) >= _BENT_LANE_CAP:
        _BENT_LANES.clear()
    _BENT_LANES[id(polyline)] = (polyline, points, metrics)
    return points, metrics


def _point_tuples(polyline: tuple[Point, ...]) -> tuple[tuple[float, float], ...]:
    """``tuple(p.to_tuple() for p in polyline)``, by the kernel while
    ``Point.to_tuple`` is the shipped function with its shipped code."""

    if (
        _lane_kernel is not None
        and Point.to_tuple is _POINT_TO_TUPLE
        and _POINT_TO_TUPLE.__code__ is _POINT_TO_TUPLE_CODE
    ):
        points = _lane_kernel.point_tuples(polyline, Point)
        if points is not None:
            return points
    return tuple(p.to_tuple() for p in polyline)


def _full_speed_travel(metro: Metro, dt_ms: int) -> float:
    """``move_metro``'s travel this tick when the Metro targets its top speed."""

    speed = metro.speed
    if speed < metro.max_speed:
        speed = min(metro.max_speed, speed + metro.acceleration_per_ms * dt_ms)
    elif speed > metro.max_speed:
        speed = max(metro.max_speed, speed - metro.deceleration_per_ms * dt_ms)
    return ((metro.speed + speed) / 2) * dt_ms


class Path:
    def __init__(self, color: Color) -> None:
        self.id = f"Path-{uuid()}"
        self.color = color
        self.stations: List[Station] = []
        self.metros: List[Metro] = []
        self.is_looped = False
        self.is_being_created = False
        self.temp_point: Point | None = None
        self.segments: List[Segment] = []
        self.path_segments: List[PathSegment] = []
        self.padding_segments: List[PaddingSegment] = []
        self.path_order = 0
        # "straight" keeps the single-chord geometry older artifacts replay on;
        # the Mediator stamps "octilinear" on the lines of new games.
        self.line_geometry = "straight"
        # "original-routed" only: each hop's configured corner, keyed by (start
        # station id, end station id), and what new hops are ranked against.
        self.hop_corners: dict = {}
        self.bend_context = None

    def __repr__(self) -> str:
        return self.id

    def add_station(self, station: Station) -> None:
        self.stations.append(station)
        self.update_segments()

    def update_segments(self) -> None:
        metro_progress: dict[Metro, float] = {}
        for metro in self.metros:
            segment = metro.current_segment
            if segment is None:
                continue
            if segment.is_bent:
                metro_progress[metro] = segment.progress_of(metro.position)
                continue
            dx = segment.segment_end.left - segment.segment_start.left
            dy = segment.segment_end.top - segment.segment_start.top
            length_squared = dx * dx + dy * dy
            if length_squared <= 0:
                metro_progress[metro] = 0.0
                continue
            projected = (
                (metro.position.left - segment.segment_start.left) * dx
                + (metro.position.top - segment.segment_start.top) * dy
            ) / length_squared
            metro_progress[metro] = max(0.0, min(1.0, projected))

        self.segments = []
        self.path_segments = []
        self.padding_segments = []
        corners = self._configure_hops()

        for i in range(len(self.stations) - 1):
            self.path_segments.append(
                PathSegment(
                    self.color,
                    self.stations[i],
                    self.stations[i + 1],
                    self.path_order,
                    self.line_geometry,
                    corners[i],
                )
            )

        if self.is_looped:
            self.path_segments.append(
                PathSegment(
                    self.color,
                    self.stations[-1],
                    self.stations[0],
                    self.path_order,
                    self.line_geometry,
                    corners[-1],
                )
            )

        for i in range(len(self.path_segments) - 1):
            padding_segment = PaddingSegment(
                self.color,
                self.path_segments[i].segment_end,
                self.path_segments[i + 1].segment_start,
            )
            self.padding_segments.append(padding_segment)
            self.segments.append(self.path_segments[i])
            self.segments.append(padding_segment)

        if self.path_segments:
            self.segments.append(self.path_segments[-1])

        if self.is_looped:
            padding_segment = PaddingSegment(
                self.color,
                self.path_segments[-1].segment_end,
                self.path_segments[0].segment_start,
            )
            self.padding_segments.append(padding_segment)
            self.segments.append(padding_segment)

        for metro in self.metros:
            if not self.segments:
                metro.current_segment = None
                metro.current_segment_idx = 0
                continue
            metro.current_segment_idx = min(
                metro.current_segment_idx, len(self.segments) - 1
            )
            metro.current_segment = self.segments[metro.current_segment_idx]
            if metro.current_station is not None:
                metro.position = metro.current_station.position
                continue
            progress = metro_progress.get(metro)
            if progress is None:
                continue
            if metro.current_segment.is_bent:
                metro.position = metro.current_segment.point_at_progress(progress)
                continue
            start = metro.current_segment.segment_start
            end = metro.current_segment.segment_end
            metro.position = Point(
                start.left + (end.left - start.left) * progress,
                start.top + (end.top - start.top) * progress,
            )

    def draw(self, surface: pygame.surface.Surface, path_order: int) -> None:
        # Legacy direct drawing stays observational while honoring its lane.
        from rendering.layout import build_visual_path

        layout = build_visual_path(self, float(path_order), path_order_shift)
        for segment in layout.segments:
            points = segment.polyline
            for first, second in zip(points, points[1:]):
                pygame.draw.line(surface, self.color, first, second, path_width)

        if self.temp_point:
            rubber_start = self.stations[-1].position.to_tuple()
            rubber_end = self.temp_point.to_tuple()
            points = (rubber_start, rubber_end)
            if is_bent(self.line_geometry):
                points = lane(self.line_geometry, rubber_start, rubber_end, 0.0)
            for first, second in zip(points, points[1:]):
                pygame.draw.line(surface, self.color, first, second, path_width)

    def rebuild_geometry(self) -> None:
        """Rebuild logical centerline geometry after a topology/position edit."""

        self.update_segments()

    def set_temporary_point(self, temp_point: Point) -> None:
        self.temp_point = temp_point

    def remove_temporary_point(self) -> None:
        self.temp_point = None

    def set_loop(self) -> None:
        self.is_looped = True
        self.update_segments()

    def remove_loop(self) -> None:
        self.is_looped = False
        self.update_segments()

    def _configure_hops(self) -> list:
        """Each hop's corner: kept once configured, new ones ranked (bend_order)."""

        hops = len(self.stations) - 1 + (1 if self.is_looped else 0)
        if self.line_geometry != "original-routed" or hops <= 0:
            return [None] * max(hops, 0)
        from bend_order import line_corners
        from crossings import hop_keys

        in_water, others = (
            self.bend_context() if self.bend_context is not None else (None, ())
        )
        keys = hop_keys(self.stations, self.is_looped)
        corners = line_corners(
            [station.position.to_tuple() for station in self.stations],
            self.is_looped,
            in_water=in_water,
            others=others,
            keep=lambda index: self.hop_corners.get(keys[index], False),
        )
        self.hop_corners = dict(zip(keys, corners))
        return corners

    def add_metro(self, metro: Metro) -> None:
        metro.shape.color = self.color
        metro.current_segment = self.segments[metro.current_segment_idx]
        metro.position = metro.current_segment.segment_start
        metro.path_id = self.id
        self.metros.append(metro)

    def move_metro(
        self,
        metro: Metro,
        dt_ms: int,
        should_stop_at_next_station: bool | Callable[[], bool] = False,
    ) -> None:
        """Advance ``metro`` along its segment by ``dt_ms``.

        ``should_stop_at_next_station`` may be a zero-argument callable. It is
        then asked only when its answer is read (inside braking distance, or on
        reaching the segment end), and before this method changes any state, so
        a costly station-service query runs only on the ticks that need it.
        """

        assert metro.current_segment is not None
        if metro.current_station is not None and metro.stop_time_remaining_ms > 0:
            metro.just_arrived_and_stopped = False
            return

        if metro.is_forward:
            dst_station = metro.current_segment.end_station
            dst_position = metro.current_segment.segment_end
        else:
            dst_station = metro.current_segment.start_station
            dst_position = metro.current_segment.segment_start

        start_point = metro.position
        end_point = dst_position
        bent_points: tuple[tuple[float, float], ...] | None = None
        if metro.current_segment.is_bent:
            # Octilinear bend: drive the drawn polyline, not the chord.
            # A cached hop is measured and coasted in the kernel. A miss, a
            # moved vertex, braking, or an arrival falls through to Python.
            polyline = metro.current_segment.polyline
            found = _BENT_LANES.get(id(polyline))
            capped = getattr(metro, "speed_cap", None) is not None
            if (
                not capped
                and found is not None
                and found[0] is polyline
                and _lane_kernel is not None
                and _lane_kernel.coast_prepared(
                    metro,
                    dt_ms,
                    polyline,
                    found[1],
                    found[2],
                    should_stop_at_next_station,
                )
            ):
                return
            bent_points, lane = _bent_lane(polyline)
            travelled = lane.distance_from_start(start_point.to_tuple())
            total = lane.total
            dist = max(0.0, total - travelled) if metro.is_forward else travelled
            degrees = lane.heading_at_distance(bent_points, travelled, metro.is_forward)
            if (
                not capped
                and _lane_kernel is not None
                and _lane_kernel.coast_bent(
                    metro,
                    dt_ms,
                    dist,
                    travelled,
                    degrees,
                    metro.is_forward,
                    lane,
                    bent_points,
                    should_stop_at_next_station,
                )
            ):
                return
        else:
            dist = distance(start_point, end_point)
            direct = direction(start_point, end_point)
            radians = math.atan2(direct.top, direct.left)
            degrees = math.degrees(radians)

        if metro.deceleration_per_ms > 0:
            stopping_distance = (metro.speed * metro.speed) / (
                2 * metro.deceleration_per_ms
            )
        else:
            stopping_distance = 0
        stop = should_stop_at_next_station
        if callable(stop):
            # The answer is read by the braking test or the arrival branch
            # below; written as their own comparisons so NaN asks too.
            ask = dist <= stopping_distance
            if not ask:
                try:
                    ask = not dist > _full_speed_travel(metro, dt_ms)
                except OverflowError:
                    # dt_ms is too large for float arithmetic. The eager order
                    # asked, then wrote the heading, then failed on the same
                    # multiplication below, so ask and let that raise.
                    ask = True
            stop = ask and stop()

        metro.just_arrived_and_stopped = False
        metro.shape.set_degrees(degrees)
        if stop:
            target_speed = 0 if dist <= stopping_distance else metro.max_speed
        else:
            target_speed = metro.max_speed
        cap = getattr(metro, "speed_cap", None)
        if cap is not None and target_speed > cap:
            target_speed = cap  # crossing another line (crossing_slowdown.py)

        start_speed = metro.speed
        if metro.speed < target_speed:
            metro.speed = min(
                target_speed,
                metro.speed + metro.acceleration_per_ms * dt_ms,
            )
        elif metro.speed > target_speed:
            metro.speed = max(
                target_speed,
                metro.speed - metro.deceleration_per_ms * dt_ms,
            )
        travel_dist_in_dt = ((start_speed + metro.speed) / 2) * dt_ms
        # metro is not at one end of segment
        if dist > travel_dist_in_dt:
            metro.current_station = None
            if bent_points is None:
                metro.position += direct * travel_dist_in_dt
            else:
                step = travel_dist_in_dt if metro.is_forward else -travel_dist_in_dt
                metro.position = Point(
                    *lane.point_at_distance(bent_points, travelled + step)
                )
        # metro is at one end of segment
        else:
            metro.current_station = dst_station
            metro.position = dst_position
            if stop:
                metro.speed = 0
                metro.just_arrived_and_stopped = True
            if len(self.segments) == 1:
                metro.is_forward = not metro.is_forward
            elif metro.current_segment_idx == len(self.segments) - 1:
                if metro.is_forward:
                    if self.is_looped:
                        metro.current_segment_idx = 0
                    else:
                        metro.is_forward = False
                else:
                    # Backward on the last segment steps back on a loop too;
                    # wrapping to 0 bounced the train at the seam forever.
                    metro.current_segment_idx -= 1
            elif metro.current_segment_idx == 0:
                if metro.is_forward:
                    metro.current_segment_idx += 1
                else:
                    if self.is_looped:
                        metro.current_segment_idx = len(self.segments) - 1
                    else:
                        metro.is_forward = True
            else:
                if metro.is_forward:
                    metro.current_segment_idx += 1
                else:
                    metro.current_segment_idx -= 1

            metro.current_segment = self.segments[metro.current_segment_idx]
