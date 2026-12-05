"""Stops a train always makes: line ends and sharp turns (``mm-current-7``).

A train approaching a stop stops there when the connection is not continuous, and
otherwise only if someone will board or alight. A connection is continuous when the
two tracks leave the station in 8-way directions more than one step apart
(exits at most 45 degrees apart are a sharp turn). Every line end is discontinuous.
A track's exit
direction is the first leg of the hop's octilinear centerline, rounded to the nearest
45 degrees (under "octilinear" a hop shorter than the minimum leg is one straight leg;
under "original" no hop is). Exit directions are a geometric approximation,
not a complete platform-layout model.
"""

from __future__ import annotations

import math
from typing import Any

from config import line_min_leg
from line_geometry import centerline
from line_shapes import centerline_min_leg


def exit_direction(station: Any, other: Any, min_leg: float = line_min_leg) -> int:
    """The 8-way direction (0 = east, counting clockwise on screen) in which the
    track from ``station`` to ``other`` leaves ``station``."""

    points = centerline(station.position.to_tuple(), other.position.to_tuple(), min_leg)
    (x0, y0), (x1, y1) = points[0], points[1]
    return round(math.atan2(y1 - y0, x1 - x0) / (math.pi / 4)) % 8


def _sharp(station: Any, before: Any, after: Any, min_leg: float) -> bool:
    step = (
        exit_direction(station, before, min_leg)
        - exit_direction(station, after, min_leg)
    ) % 8
    return min(step, 8 - step) <= 1


def forced_stop(path: Any, station: Any) -> bool:
    """Whether a train on ``path`` must stop at ``station`` with no one to serve."""

    stations = path.stations
    count = len(stations)
    if getattr(path, "line_geometry", None) == "original-routed":
        return _routed_forced_stop(path, station)
    min_leg = centerline_min_leg(getattr(path, "line_geometry", "octilinear"))
    looped = path.is_looped and count >= 3
    for index, candidate in enumerate(stations):
        if candidate is not station:
            continue
        if not looped and index in (0, count - 1):
            return True
        if _sharp(station, stations[index - 1], stations[(index + 1) % count], min_leg):
            return True
    return False


def _routed_forced_stop(path: Any, station: Any) -> bool:
    """``forced_stop`` on configured hops: each track's exit leaves along its own
    first leg toward the hop's corner (bend_order)."""

    from bend_order import difference, exit_direction

    segments = path.path_segments
    count = len(path.stations)
    looped = path.is_looped and count >= 3
    for index, candidate in enumerate(path.stations):
        if candidate is not station:
            continue
        if not looped and index in (0, count - 1):
            return True
        before = segments[index - 1]  # arrives at station (its end)
        after = segments[index % len(segments)]  # leaves station (its start)
        here = station.position.to_tuple()
        back = exit_direction(
            here, before.start_station.position.to_tuple(), before.corner
        )
        on = exit_direction(here, after.end_station.position.to_tuple(), after.corner)
        return difference(back, on) <= 1
    return False
