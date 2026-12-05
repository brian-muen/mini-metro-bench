"""Choose which leg of a bent hop comes first (``"original-routed"``).

A hop between two stations that are not lined up has two shapes: leave the start
station along the octant nearest the station-to-station vector, or along the other
octant bracketing it. The first candidate wins, ranked by

1. no tunnel (the shape stays out of the water) before a tunnel;
2. fewer crossings of other lines;
3. the start station's direction: on a hop shorter than 65 game units that continues
   the line's previous hop, the first leg nearest straight on from it; otherwise the
   first leg nearest the start stop's current direction, north for a new stop;
4. otherwise the octant-first shape, generated first (the sort is stable).

The start station is the one the hop is drawn from, so a line's hops follow its station
order. A hop keeps its shape once configured (``Path.hop_corners``);
only a hop between a new pair of stations is configured again.

This is an approximation without platform availability or centre-platform ranking:
the simulator has no per-station platform slots. The starting direction of a new
link stop is taken as north (0).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

Position = tuple[float, float]
Polyline = tuple[Position, ...]

GEOMETRY = "original-routed"
# Game units times 30/36 (a 36-unit station is 30 px here).
SHORT_HOP = 65 * 30 / 36
NORTH = 0
_STEP = math.sqrt(0.5)
# Direction index 0 = north (screen up), counting clockwise.
_UNITS = (
    (0.0, -1.0),
    (_STEP, -_STEP),
    (1.0, 0.0),
    (_STEP, _STEP),
    (0.0, 1.0),
    (-_STEP, _STEP),
    (-1.0, 0.0),
    (-_STEP, -_STEP),
)


def direction(vector: Position) -> int:
    """The octant nearest ``vector`` (0 = north, clockwise on screen)."""

    return round(math.atan2(vector[0], -vector[1]) / (math.pi / 4)) % 8


def difference(a: int, b: int) -> int:
    """Circular distance between two octants, 0 to 4."""

    step = (a - b) % 8
    return min(step, 8 - step)


def _aligned(d: Position) -> bool:
    dx, dy = abs(d[0]), abs(d[1])
    scale = max(dx, dy, 1e-12)
    return dx <= 1e-9 * scale or dy <= 1e-9 * scale or abs(dx - dy) <= 1e-9 * scale


def candidates(start: Position, end: Position) -> list[tuple[int, Position]]:
    """The two shapes of a bent hop as (first-leg direction, corner), octant first.

    Empty when the stations are lined up (one straight leg).
    """

    d = (end[0] - start[0], end[1] - start[1])
    if _aligned(d):
        return []
    near = direction(d)
    angle = math.atan2(d[0], -d[1]) / (math.pi / 4)
    other = (near + (1 if angle - round(angle) > 0 else -1)) % 8
    u, v = _UNITS[near], _UNITS[other]
    # d = a * u + b * v with a, b >= 0.
    det = u[0] * v[1] - u[1] * v[0]
    a = (d[0] * v[1] - d[1] * v[0]) / det
    b = (u[0] * d[1] - u[1] * d[0]) / det
    return [
        (near, (start[0] + u[0] * a, start[1] + u[1] * a)),
        (other, (start[0] + v[0] * b, start[1] + v[1] * b)),
    ]


def _cross(p: Position, q: Position, r: Position) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _proper_intersection(a: Position, b: Position, c: Position, d: Position) -> bool:
    d1, d2 = _cross(c, d, a), _cross(c, d, b)
    d3, d4 = _cross(a, b, c), _cross(a, b, d)
    return d1 * d2 < 0 and d3 * d4 < 0


def crossings(legs: Polyline, others: Sequence[Polyline]) -> int:
    """How many other lines' legs ``legs`` crosses (touching at a station does not count)."""

    count = 0
    for i in range(len(legs) - 1):
        for other in others:
            for j in range(len(other) - 1):
                if _proper_intersection(legs[i], legs[i + 1], other[j], other[j + 1]):
                    count += 1
    return count


def choose(
    start: Position,
    end: Position,
    *,
    previous_leg: int | None = None,
    in_water: Callable[[Polyline], bool] | None = None,
    others: Sequence[Polyline] = (),
) -> Position | None:
    """The corner of the hop from ``start`` to ``end``, or None if it has no bend.

    ``previous_leg`` is the octant of the line's previous hop as it arrives at
    ``start``; ``in_water`` says whether a shape needs a tunnel; ``others`` are the
    other lines' legs.
    """

    shapes = candidates(start, end)
    if not shapes:
        return None
    short = math.dist(start, end) < SHORT_HOP and previous_leg is not None

    def rank(item: tuple[int, tuple[int, Position]]) -> tuple:
        order, (first, corner) = item
        legs = (start, corner, end)
        tunnel = bool(in_water(legs)) if in_water is not None else False
        aim = previous_leg if short else NORTH
        return (tunnel, crossings(legs, others), difference(first, aim), order)

    return min(enumerate(shapes), key=rank)[1][1]


def exit_direction(start: Position, end: Position, corner: Position | None) -> int:
    """The octant in which the hop leaves ``start`` toward ``end``."""

    target = end if corner is None else corner
    return direction((target[0] - start[0], target[1] - start[1]))


def line_corners(
    positions: Sequence[Position],
    is_looped: bool,
    *,
    in_water: Callable[[Polyline], bool] | None = None,
    others: Sequence[Polyline] = (),
    keep: Callable[[int], Position | None | bool] | None = None,
) -> list[Position | None]:
    """The corner of each hop of a line, in station order (plus the loop closure).

    ``keep(i)`` returns a hop's already configured corner (None for a straight one),
    or False when hop ``i`` is new and must be chosen.
    """

    hops = [(positions[i], positions[i + 1]) for i in range(len(positions) - 1)]
    if is_looped and len(positions) >= 3:
        hops.append((positions[-1], positions[0]))
    corners: list[Position | None] = []
    for index, (start, end) in enumerate(hops):
        kept = keep(index) if keep is not None else False
        if kept is not False:
            corners.append(kept)
            continue
        previous = None
        if index > 0:
            p_start, p_end = hops[index - 1]
            p_corner = corners[index - 1]
            source = p_start if p_corner is None else p_corner
            previous = direction((p_end[0] - source[0], p_end[1] - source[1]))
        corners.append(
            choose(start, end, previous_leg=previous, in_water=in_water, others=others)
        )
    return corners
