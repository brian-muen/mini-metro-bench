"""Octilinear (0/45/90 degree) line routing.

Pure and dependency-light: plain ``(left, top)`` tuples, no ``pygame``, ``entity``
or ``mediator`` imports, so entities, the renderer, crossings and replacement
validation can all consume ONE definition of a line's shape.

A hop between two consecutive stations is at most two legs, each horizontal,
vertical or exactly 45 degrees.  The bend rule is deterministic and reversal
stable, because it is defined on the CANONICAL station order (the same
``sorted((a, b))`` order the lane offsets already use): with ``S`` the
leftmost station (ties: topmost) and ``E`` the other one,

* the AXIS-ALIGNED leg is attached to ``S`` and the 45 degree leg to ``E``;
* a shallow hop (``|dx| > |dy|``) runs horizontally for ``|dx| - |dy|`` first;
* a steep hop (``|dy| > |dx|``) runs vertically for ``|dy| - |dx|`` first;
* a hop already horizontal, vertical or exactly diagonal has no bend.

Travelling ``B -> A`` yields exactly the reversed vertices of ``A -> B``.  A
hop whose axis leg or diagonal leg would be shorter than ``min_leg`` pixels is
drawn as one straight leg instead: a lane offset would otherwise fold such a
tiny leg back on itself.  ``min_leg`` must exceed ``tan(22.5 degrees)`` times the
widest lane shift (the mitre shortens an inner leg by that much);
``test_octilinear_lines`` pins that relationship for the shipped config.

The sharp vertices are the ``centerline`` (what river crossings count).  A
lane polyline offsets that centerline sideways with a mitred bend and then
rounds the bend with a quadratic Bezier (8 chords), so the drawn and driven shape is one
polyline with no separate "render curve".
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import accel

_lane_kernel = accel.load("lane")

Position = tuple[float, float]
Polyline = tuple[Position, ...]

LINE_GEOMETRIES = ("straight", "octilinear", "original", "original-routed")

# Bezier subdivisions of a rounded bend (8 chords).
_FILLET_SAMPLES = tuple(k / 8 for k in range(1, 8))


def _canonical(a: Position, b: Position) -> tuple[Position, Position, bool]:
    if a <= b:
        return a, b, False
    return b, a, True


def _bend_point(start: Position, end: Position) -> Position | None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    abs_dx, abs_dy = abs(dx), abs(dy)
    if abs_dx == 0 or abs_dy == 0 or abs_dx == abs_dy:
        return None
    if abs_dx > abs_dy:
        return (start[0] + math.copysign(abs_dx - abs_dy, dx), start[1])
    return (start[0], start[1] + math.copysign(abs_dy - abs_dx, dy))


def _canonical_centerline(
    start: Position, end: Position, min_leg: float
) -> tuple[Position, ...]:
    bend = _bend_point(start, end)
    if bend is None:
        return (start, end)
    first = math.dist(start, bend)
    second = math.dist(bend, end)
    if first < min_leg or second < min_leg:
        return (start, end)
    return (start, bend, end)


def centerline(a: Position, b: Position, min_leg: float) -> Polyline:
    """Sharp octilinear vertices from ``a`` to ``b`` (two or three of them)."""

    start, end, flipped = _canonical(a, b)
    vertices = _canonical_centerline(start, end, min_leg)
    return tuple(reversed(vertices)) if flipped else vertices


def centerline_legs(
    positions: Sequence[Position], is_looped: bool, min_leg: float
) -> list[Polyline]:
    """One centerline polyline per route hop (plus the loop closure hop)."""

    hops = [
        centerline(positions[i], positions[i + 1], min_leg)
        for i in range(len(positions) - 1)
    ]
    # A 2-station loop retraces its single hop; it adds no new geometry.
    if is_looped and len(positions) >= 3:
        hops.append(centerline(positions[-1], positions[0], min_leg))
    return hops


def _unit(a: Position, b: Position) -> Position:
    length = math.dist(a, b)
    if length == 0:
        return (0.0, 0.0)
    return ((b[0] - a[0]) / length, (b[1] - a[1]) / length)


def _fillet(
    previous: Position, bend: Position, following: Position, setback: float
) -> Polyline:
    first = math.dist(previous, bend)
    second = math.dist(bend, following)
    distance = max(0.0, min(setback, first / 2, second / 2))
    u_in = _unit(previous, bend)
    u_out = _unit(bend, following)
    p0 = (bend[0] - u_in[0] * distance, bend[1] - u_in[1] * distance)
    p2 = (bend[0] + u_out[0] * distance, bend[1] + u_out[1] * distance)
    curve = []
    for t in _FILLET_SAMPLES:
        a, b, c = (1 - t) * (1 - t), 2 * t * (1 - t), t * t
        curve.append(
            (
                a * p0[0] + b * bend[0] + c * p2[0],
                a * p0[1] + b * bend[1] + c * p2[1],
            )
        )
    return (p0, *curve, p2)


def lane_polyline(
    a: Position,
    b: Position,
    shift: float,
    min_leg: float,
    setback: float,
) -> Polyline:
    """The octilinear lane from ``a`` to ``b`` offset sideways by ``shift``.

    The lane is on the same side for ``a -> b`` and ``b -> a`` (the normal is
    taken from the canonical order), so reversed hops stay parallel.  Two
    vertices for an unbent hop; eleven (ends plus a rounded bend) otherwise.
    """

    start, end, flipped = _canonical(a, b)
    sharp = _canonical_centerline(start, end, min_leg)
    if len(sharp) == 2:
        u = _unit(start, end)
        normal = (-u[1], u[0])
        lane: Polyline = tuple(
            (p[0] + normal[0] * shift, p[1] + normal[1] * shift) for p in sharp
        )
    else:
        u1 = _unit(sharp[0], sharp[1])
        u2 = _unit(sharp[1], sharp[2])
        n1 = (-u1[1], u1[0])
        n2 = (-u2[1], u2[0])
        miter = shift / (1 + n1[0] * n2[0] + n1[1] * n2[1])
        first = (start[0] + n1[0] * shift, start[1] + n1[1] * shift)
        bend = (
            sharp[1][0] + (n1[0] + n2[0]) * miter,
            sharp[1][1] + (n1[1] + n2[1]) * miter,
        )
        last = (end[0] + n2[0] * shift, end[1] + n2[1] * shift)
        lane = (first, *_fillet(first, bend, last, setback), last)
    return tuple(reversed(lane)) if flipped else lane


def polyline_length(points: Sequence[Position]) -> float:
    return sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def locate(points: Sequence[Position], position: Position) -> tuple[int, float]:
    """Nearest sub-segment index and fraction (0..1) of ``position``."""

    best_index, best_fraction, best_gap = 0, 0.0, math.inf
    for index in range(len(points) - 1):
        ax, ay = points[index]
        bx, by = points[index + 1]
        dx, dy = bx - ax, by - ay
        length_squared = dx * dx + dy * dy
        if length_squared <= 0:
            fraction = 0.0
        else:
            fraction = max(
                0.0,
                min(
                    1.0,
                    ((position[0] - ax) * dx + (position[1] - ay) * dy)
                    / length_squared,
                ),
            )
        gap = math.dist(position, (ax + dx * fraction, ay + dy * fraction))
        if gap < best_gap - 1e-12:
            best_index, best_fraction, best_gap = index, fraction, gap
    return best_index, best_fraction


def distance_from_start(points: Sequence[Position], position: Position) -> float:
    """Arc length from the first vertex to ``position`` projected on the line."""

    index, fraction = locate(points, position)
    before = polyline_length(points[: index + 1])
    return before + fraction * math.dist(points[index], points[index + 1])


def point_at_distance(points: Sequence[Position], distance: float) -> Position:
    """The point ``distance`` along the line from its first vertex (clamped)."""

    remaining = max(0.0, distance)
    for index in range(len(points) - 1):
        length = math.dist(points[index], points[index + 1])
        if remaining <= length and length > 0:
            fraction = remaining / length
            ax, ay = points[index]
            bx, by = points[index + 1]
            return (ax + (bx - ax) * fraction, ay + (by - ay) * fraction)
        remaining -= length
    return points[-1]


def heading_at_distance(
    points: Sequence[Position], distance: float, forward: bool = True
) -> float:
    """Travel heading in degrees at ``distance`` along the line.

    ``forward=False`` is the heading when travelling toward the first vertex.
    At a vertex the sub-segment being entered decides, and zero-length
    sub-segments are skipped.
    """

    remaining = max(0.0, distance)
    chosen = None
    for index in range(len(points) - 1):
        length = math.dist(points[index], points[index + 1])
        if length <= 0:
            continue
        chosen = index
        if remaining < length if forward else remaining <= length:
            break
        remaining -= length
    if chosen is None:
        return 0.0
    ax, ay = points[chosen]
    bx, by = points[chosen + 1]
    dx, dy = (bx - ax, by - ay) if forward else (ax - bx, ay - by)
    heading = math.degrees(math.atan2(dy, dx))
    return 180.0 if math.isclose(heading, -180.0) else heading


class LaneMetrics:
    """Cached lengths of one polyline, for a Metro driving it every tick.

    Each method returns exactly (bit for bit) what the module function of the
    same name returns for the ``points`` it was built from, using those
    functions' own expressions. ``lane_metrics`` shares one entry between equal
    coordinate tuples that differ in int/float type or the sign of a zero, so
    only quantities those differences cannot change are cached (lengths, and
    the projection ``locate`` compares, for coordinates below
    ``_EXACT_COORDINATE``); anything returned as a coordinate or heading is
    computed from the caller's ``points``.
    """

    __slots__ = ("_legs", "_lengths", "_before", "total", "_kernel", "_built_from")

    def __init__(self, points: Sequence[Position]) -> None:
        legs = []
        for index in range(len(points) - 1):
            ax, ay = points[index]
            bx, by = points[index + 1]
            dx, dy = bx - ax, by - ay
            legs.append((ax, ay, dx, dy, dx * dx + dy * dy))
        self._legs = tuple(legs)
        self._lengths = tuple(
            math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)
        )
        self._before = tuple(
            polyline_length(points[: i + 1]) for i in range(len(points) - 1)
        )
        self.total = polyline_length(points)
        # A subclass may route its methods elsewhere; it runs the Python.
        self._kernel = (
            None
            if _lane_kernel is None or type(self) is not LaneMetrics
            else _lane_kernel.build(self._legs, self._lengths, self._before)
        )
        self._built_from = (self._legs, self._lengths, self._before)

    def _live_kernel(self):
        """The kernel while the tables it copied are still the instance's."""

        if self._kernel is None:
            return None
        built_from = self._built_from
        if (
            built_from[0] is not self._legs
            or built_from[1] is not self._lengths
            or built_from[2] is not self._before
        ):
            return None
        return self._kernel

    def locate(self, position: Position) -> tuple[int, float]:
        kernel = self._live_kernel()
        if kernel is not None:
            found = _lane_kernel.locate(kernel, position)
            if found is not None:
                return found
        px, py = position
        best_index, best_fraction, best_gap = 0, 0.0, math.inf
        for index, (ax, ay, dx, dy, length_squared) in enumerate(self._legs):
            if length_squared <= 0:
                fraction = 0.0
            else:
                # max(0.0, min(1.0, v)) spelled out, keeping its tie behaviour.
                fraction = ((px - ax) * dx + (py - ay) * dy) / length_squared
                fraction = fraction if fraction < 1.0 else 1.0
                fraction = fraction if fraction > 0.0 else 0.0
            gap = math.dist(position, (ax + dx * fraction, ay + dy * fraction))
            if gap < best_gap - 1e-12:
                best_index, best_fraction, best_gap = index, fraction, gap
        return best_index, best_fraction

    def distance_from_start(self, position: Position) -> float:
        kernel = self._live_kernel()
        if (
            kernel is not None
            and type(self).locate is _LOCATE
            and _LOCATE.__code__ is _LOCATE_CODE
        ):
            found = _lane_kernel.distance_from_start(kernel, position)
            if found is not None:
                return found
        index, fraction = self.locate(position)
        return self._before[index] + fraction * self._lengths[index]

    def point_at_distance(
        self, points: Sequence[Position], distance: float
    ) -> Position:
        kernel = self._live_kernel()
        if kernel is not None and type(points) is tuple:
            found = _lane_kernel.point_at_distance(kernel, points, distance)
            if found is not None:
                return found
        remaining = max(0.0, distance)
        for index, length in enumerate(self._lengths):
            if remaining <= length and length > 0:
                fraction = remaining / length
                ax, ay = points[index]
                bx, by = points[index + 1]
                return (ax + (bx - ax) * fraction, ay + (by - ay) * fraction)
            remaining -= length
        return points[-1]

    def heading_at_distance(
        self, points: Sequence[Position], distance: float, forward: bool = True
    ) -> float:
        kernel = self._live_kernel()
        if kernel is not None and type(points) is tuple:
            found = _lane_kernel.heading_at_distance(kernel, points, distance, forward)
            if found is not None:
                return found
        remaining = max(0.0, distance)
        chosen = None
        for index, length in enumerate(self._lengths):
            if length <= 0:
                continue
            chosen = index
            if remaining < length if forward else remaining <= length:
                break
            remaining -= length
        if chosen is None:
            return 0.0
        ax, ay = points[chosen]
        bx, by = points[chosen + 1]
        dx, dy = (bx - ax, by - ay) if forward else (ax - bx, ay - by)
        heading = math.degrees(math.atan2(dy, dx))
        return 180.0 if math.isclose(heading, -180.0) else heading


# The kernel's distance_from_start stands in for this locate only.
_LOCATE = LaneMetrics.locate
_LOCATE_CODE = _LOCATE.__code__
_LANE_METRICS: dict[tuple[Position, ...], LaneMetrics] = {}
# Below this magnitude int and float coordinates give identical legs (squares
# stay exact in a double), so an int-keyed and a float-keyed lane may share.
_EXACT_COORDINATE = 2.0**24


def lane_metrics(points: tuple[Position, ...]) -> LaneMetrics:
    """The cached ``LaneMetrics`` of ``points`` (built on first use).

    Lanes with a coordinate at or past ``_EXACT_COORDINATE`` (or NaN) are never
    cached: an equal key of the other numeric type could need other rounding.
    """

    metrics = _LANE_METRICS.get(points)
    if metrics is None:
        metrics = LaneMetrics(points)
        if all(abs(c) < _EXACT_COORDINATE for point in points for c in point):
            if len(_LANE_METRICS) >= 4096:
                _LANE_METRICS.clear()
            _LANE_METRICS[points] = metrics
    return metrics


def validate_geometry(value: object) -> str:
    """Return ``value`` if it names a line geometry, else raise a named error."""

    if value not in LINE_GEOMETRIES:
        raise ValueError(
            f"Unknown line_geometry {value!r}; expected one of "
            f"{', '.join(repr(name) for name in LINE_GEOMETRIES)}."
        )
    return str(value)
