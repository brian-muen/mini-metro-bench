"""Trains slow down where another line crosses theirs (``mm-current-11``).

Crossing points are measured along each track. A train's target
speed is 0.4 of its top speed while it is within 30
game units of one along the track, or while the point its braking distance down to
that speed reaches is. Tunnels do not slow a train.

Each tick ``apply`` sets ``metro.speed_cap`` (None for no cap), which
``Path.move_metro`` honours. Only crossings on the hop a train is driving are looked
at; this approximation does not look ahead into the next hop. A train finishing its
run after its line was removed (``held_trains``) is not slowed.
"""

from __future__ import annotations

import math
from typing import Any

SLOW = 0.4
WINDOW = 30 * 30 / 36  # 30 game units
_EPS = 1e-6


def enabled(host: Any) -> bool:
    return getattr(getattr(host, "ruleset", None), "line_crossing_slowdown", False)


def _points(segment: Any) -> tuple[tuple[float, float], ...]:
    return tuple(point.to_tuple() for point in segment.polyline)


def _crossing_distances(lane: tuple, others: list[tuple]) -> list[float]:
    """Distances along ``lane`` at which another line's lane crosses it."""

    found: list[float] = []
    walked = 0.0
    for i in range(len(lane) - 1):
        a, b = lane[i], lane[i + 1]
        length = math.dist(a, b)
        for other in others:
            for j in range(len(other) - 1):
                c, d = other[j], other[j + 1]
                denom = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
                if denom == 0:
                    continue  # parallel: lanes running side by side do not cross
                t = (
                    (c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])
                ) / denom
                u = (
                    (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
                ) / denom
                # Vertices count (a crossing can fall on a bend's arc vertex); the
                # repeat at a shared vertex is merged below.
                if 0 <= t <= 1 and 0 <= u <= 1:
                    found.append(walked + t * length)
        walked += length
    marks: list[float] = []
    for mark in sorted(found):
        # Touching at either station is not a crossing; merge vertex repeats.
        if mark <= _EPS or mark >= walked - _EPS:
            continue
        if not marks or mark - marks[-1] > _EPS:
            marks.append(mark)
    return marks


def _crossings(host: Any) -> dict:
    """Crossing distances per path segment, rebuilt whenever any lane changes."""

    paths = [p for p in host.paths if not getattr(p, "is_being_created", False)]
    key = tuple(seg.polyline for p in paths for seg in p.path_segments)
    cached = getattr(host, "_crossing_marks", None)
    if (
        cached is not None
        and len(cached[0]) == len(key)
        and all(a is b for a, b in zip(cached[0], key))
    ):
        return cached[1]
    lanes = {id(seg): _points(seg) for p in paths for seg in p.path_segments}
    table = {}
    for path in paths:
        others = [
            lanes[id(seg)]
            for other in paths
            if other is not path
            for seg in other.path_segments
        ]
        for segment in path.path_segments:
            table[id(segment)] = _crossing_distances(lanes[id(segment)], others)
    host._crossing_marks = (key, table)
    return table


def apply(host: Any) -> None:
    """Set every train's speed cap for this tick."""

    table = _crossings(host)
    for path in host.paths:
        for metro in path.metros:
            metro.speed_cap = _cap(metro, table)


def _cap(metro: Any, table: dict) -> float | None:
    segment = metro.current_segment
    marks = table.get(id(segment)) if segment is not None else None
    if not marks:
        return None
    here = segment.progress_of(metro.position) * sum(
        math.dist(a, b) for a, b in zip(_points(segment), _points(segment)[1:])
    )
    slow = SLOW * metro.max_speed
    decel = getattr(metro, "deceleration_per_ms", 0)
    brake = 0.0
    if decel > 0 and metro.speed > slow:
        brake = (metro.speed * metro.speed - slow * slow) / (2 * decel)
    ahead = here + brake if metro.is_forward else here - brake
    for mark in marks:
        if abs(here - mark) < WINDOW or abs(ahead - mark) < WINDOW:
            return slow
    return None
