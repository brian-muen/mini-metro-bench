"""Place a train on a bent visual lane from its position on the logical track.

Split from ``layout``: pure functions of plain numeric tuples, like the rest of the
visual layout, that never touch the simulation objects they read.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

Position = tuple[float, float]


def _position(value: Any) -> Position:
    if isinstance(value, tuple) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    return (float(value.left), float(value.top))


def _bent_lengths(points: Sequence[Position]) -> list[float]:
    return [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]


def _bent_heading(
    points: Sequence[Position], index: int, fraction: float, is_forward: bool
) -> float:
    """Heading along a bent lane, skipping zero-length pieces at vertices."""

    lengths = _bent_lengths(points)
    cursor = index
    if is_forward and fraction >= 1.0:
        cursor = min(index + 1, len(lengths) - 1)
    elif not is_forward and fraction <= 0.0:
        cursor = max(index - 1, 0)
    step = 1 if is_forward else -1
    for _ in lengths:
        if lengths[cursor] > 1e-12:
            ax, ay = points[cursor]
            bx, by = points[cursor + 1]
            dx, dy = (bx - ax, by - ay) if is_forward else (ax - bx, ay - by)
            heading = math.degrees(math.atan2(dy, dx))
            return 180.0 if math.isclose(heading, -180.0) else heading
        cursor = min(max(cursor + step, 0), len(lengths) - 1)
    return 0.0


def _project_bent(
    logical: Any, visual: Any, position: Position, is_forward: bool
) -> tuple[Position, float, float]:
    """Map a logical position on a bent hop to its visual lane.

    The logical lane and the visual lane are built by the same function with
    the same vertex count, so the position is carried over sub-segment by
    sub-segment: the metro stays on the same leg of the bend it drives on.
    """

    from line_geometry import locate

    logical_points = [_position(point) for point in logical.polyline]
    visual_points = visual.points
    index, fraction = locate(logical_points, position)
    index = min(index, len(visual_points) - 2)
    ax, ay = visual_points[index]
    bx, by = visual_points[index + 1]
    projected = (ax + (bx - ax) * fraction, ay + (by - ay) * fraction)
    lengths = _bent_lengths(visual_points)
    total = sum(lengths)
    progress = (
        0.0
        if total <= 0
        else (sum(lengths[:index]) + fraction * lengths[index]) / total
    )
    return (
        projected,
        max(0.0, min(1.0, progress)),
        _bent_heading(visual_points, index, fraction, is_forward),
    )


def _project_by_length(
    logical: Any, visual: Any, position: Position, is_forward: bool
) -> tuple[Position, float, float]:
    """Map a logical position to a bent visual lane with different vertices.

    The share of the logical polyline's length already covered is placed at
    the same share of the visual polyline's length.
    """

    from line_geometry import locate

    logical_points = [_position(point) for point in logical.polyline]
    logical_lengths = _bent_lengths(logical_points)
    logical_total = sum(logical_lengths)
    if logical_total <= 0:
        share = 0.0 if is_forward else 1.0
    else:
        index, fraction = locate(logical_points, position)
        walked = sum(logical_lengths[:index]) + fraction * logical_lengths[index]
        share = max(0.0, min(1.0, walked / logical_total))
    points = visual.points
    lengths = _bent_lengths(points)
    target = share * sum(lengths)
    index = 0
    while index < len(lengths) - 1 and target > lengths[index]:
        target -= lengths[index]
        index += 1
    fraction = 0.0 if lengths[index] <= 0 else min(1.0, target / lengths[index])
    ax, ay = points[index]
    bx, by = points[index + 1]
    projected = (ax + (bx - ax) * fraction, ay + (by - ay) * fraction)
    return projected, share, _bent_heading(points, index, fraction, is_forward)
