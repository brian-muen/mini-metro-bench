"""Train spacing: a train waits while the one ahead is too close (``mm-current-7``).

A train on a line with two or more trains holds at a station while the track distance
to the next train ahead in its direction, following reversals, is under 0.8 times
the line length divided by its train count. This applies when the train is at rest
with no stop time left. Line length is its one-way track length (a loop's full circuit).
An additional hold of up to 1.25 s after boarding to wait for more riders while
there is room is not modelled.
"""

from __future__ import annotations

from typing import Any

from line_geometry import polyline_length

SPACING = 0.8


def _length(segment: Any) -> float:
    return polyline_length([point.to_tuple() for point in segment.polyline])


def track_length(path: Any) -> float:
    return sum(_length(segment) for segment in path.segments)


def _offset(path: Any, metro: Any) -> float:
    """Distance from the line's start to ``metro``, along the track."""

    index = metro.current_segment_idx
    before = sum(_length(segment) for segment in path.segments[:index])
    segment = path.segments[index]
    return before + segment.progress_of(metro.position) * _length(segment)


def _circuit(path: Any, metro: Any, length: float) -> tuple[float, float]:
    """``metro``'s place on its direction's circuit, and that circuit's length.

    A line that is not a loop is run out and back, one circuit of twice its length;
    each direction of a loop is its own circuit."""

    offset = _offset(path, metro)
    if path.is_looped:
        return (offset if metro.is_forward else length - offset), length
    return (offset if metro.is_forward else 2 * length - offset), 2 * length


def gap_ahead(path: Any, metro: Any) -> float:
    """Track distance to the next train ahead of ``metro`` (infinite with none).
    Trains at the same point are ordered by their place in the line's trains."""

    length = track_length(path)
    place, circuit = _circuit(path, metro, length)
    mine = path.metros.index(metro)
    best = float("inf")
    for index, other in enumerate(path.metros):
        if other is metro or (path.is_looped and other.is_forward != metro.is_forward):
            continue
        gap = (_circuit(path, other, length)[0] - place) % circuit
        if gap > 0 or index < mine:
            best = min(best, gap)
    return best


def holds(path: Any, metro: Any) -> bool:
    """Whether ``metro``, at rest at a station, must wait for the train ahead."""

    count = len(path.metros)
    if count < 2 or metro.speed != 0 or metro.stop_time_remaining_ms > 0:
        return False
    segment = metro.current_segment
    if segment is None or metro.position not in (
        segment.segment_start,
        segment.segment_end,
    ):
        return False
    return gap_ahead(path, metro) < SPACING * track_length(path) / count
