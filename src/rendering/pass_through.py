"""A line drawn hollow where it runs over a station it does not stop at.

Track that comes within 27 game units of a station it does not connect is marked over
the stretch inside 72 game units of that station. Such a section is drawn with
a 0.3-width border on each side of the line, no dashes
and no fade, so the middle 0.4 of the width is left open. Everywhere else a line is
solid. Drawing only: nothing here touches game state.
"""

from __future__ import annotations

import math
from typing import Sequence

Position = tuple[float, float]

NEAR = 27 * 30 / 36  # the track passes this close to the station's centre
REACH = 72 * 30 / 36  # the hollow stretch: track within this of the centre
BORDER = 0.3  # each solid edge, as a fraction of the line's width
HOLLOW = 1 - 2 * BORDER


def _closest(a: Position, b: Position, c: Position) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / length2
    t = min(1.0, max(0.0, t))
    return math.hypot(a[0] + t * dx - c[0], a[1] + t * dy - c[1])


def _inside(a: Position, b: Position, c: Position, r: float) -> tuple[float, float]:
    """The parameter interval of segment ``a``-``b`` inside the circle (empty: lo > hi)."""

    dx, dy = b[0] - a[0], b[1] - a[1]
    fx, fy = a[0] - c[0], a[1] - c[1]
    qa = dx * dx + dy * dy
    qb = 2 * (fx * dx + fy * dy)
    qc = fx * fx + fy * fy - r * r
    if qa == 0:
        return (0.0, 1.0) if qc <= 0 else (1.0, 0.0)
    disc = qb * qb - 4 * qa * qc
    if disc < 0:
        return (1.0, 0.0)
    root = math.sqrt(disc)
    lo, hi = (-qb - root) / (2 * qa), (-qb + root) / (2 * qa)
    return (max(0.0, lo), min(1.0, hi))


def hollow_spans(
    polyline: Sequence[Position], centre: Position
) -> list[list[Position]]:
    """The stretches of ``polyline`` drawn hollow for a station at ``centre``."""

    points = list(polyline)
    if len(points) < 2:
        return []
    if min(_closest(a, b, centre) for a, b in zip(points, points[1:])) >= NEAR:
        return []
    spans: list[list[Position]] = []
    current: list[Position] = []
    for a, b in zip(points, points[1:]):
        lo, hi = _inside(a, b, centre, REACH)
        if lo > hi:
            if current:
                spans.append(current)
                current = []
            continue
        start = (a[0] + lo * (b[0] - a[0]), a[1] + lo * (b[1] - a[1]))
        end = (a[0] + hi * (b[0] - a[0]), a[1] + hi * (b[1] - a[1]))
        if current and current[-1] == start:
            current.append(end)
        else:
            if current:
                spans.append(current)
            current = [start, end]
        if hi < 1.0:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    return [span for span in spans if len(span) >= 2]
