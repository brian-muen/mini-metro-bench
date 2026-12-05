"""Drag a running train to any line (``mm-current-7``).

Action ``{"type": "move_locomotive", "path_index": i, "train_index": k,
"to_path_index": j, "to_station_index": s}``, with an optional ``"direction"`` of
``"forward"`` (towards the next station in line ``j``'s station list) or
``"backward"``: train ``k`` of line ``i`` (its order in that line's trains) moves to
station ``s`` (a ``structured["stations"]`` index) of line ``j``, which may be the same
line. The train must be between stations: a train stopped at a station cannot be
picked up. It then boards no one, and at its next station every rider gets off (one at
its destination is delivered, the rest wait there). It then reappears with its
carriages on line ``j``, from rest, ``DROP_SETBACK`` short of station ``s`` and
already travelling the way it will leave ``s`` (forward where the line goes on,
without a direction; at a line's end it comes in from the only side and turns there).
It drives in and stops at ``s`` only if it has someone to serve, like any arriving
train. This is an approximation of a free-position track drop: it models a drop just
short of station ``s``, rather than selecting the nearest track point and heading
to the nearer end of that hop. The setback is a simulator design choice.
"""

from __future__ import annotations

from typing import Any

from config import station_size
from drop_points import Drop
from drop_points import settle as drop_settle
from geometry.point import Point
from line_geometry import polyline_length
from path_lifecycle import PathLifecycle

ACTION = "move_locomotive"
_KEYS = {"type", "path_index", "train_index", "to_path_index", "to_station_index"}
_DIRECTIONS = {"forward": True, "backward": False}
# How far short of the station a dropped train appears, in world units: a drop on the
# line just outside the station symbol. This is a simulator design choice.
DROP_SETBACK = 2 * station_size


def _line(host: Any, value: Any, key: str) -> tuple[Any, str | None]:
    paths = host.paths
    if type(value) is not int or not 0 <= value < len(paths):
        names = (
            "there are no lines" if not paths else f"lines are L0..L{len(paths) - 1}"
        )
        return None, f"{key} {value!r} is not a line; {names}"
    path = paths[value]
    if getattr(path, "is_being_created", False) or len(path.stations) < 2:
        return None, f"L{value} is not a finished line"
    return path, None


def problem(host: Any, action: dict) -> str | None:
    """Why ``action`` cannot move a train now, or None when it can."""

    ruleset = getattr(host, "ruleset", None)
    if not getattr(ruleset, "train_relocation", False):
        return (
            f"{ACTION} is not part of rules preset {getattr(ruleset, 'name', None)!r}; "
            "use unassign_locomotive and then assign_locomotive"
        )
    if not _KEYS <= set(action) <= _KEYS | {"direction"}:
        return (
            f"{ACTION} needs the keys {', '.join(sorted(_KEYS))} "
            "and optionally direction"
        )
    source, error = _line(host, action["path_index"], "path_index")
    if error:
        return error
    target, error = _line(host, action["to_path_index"], "to_path_index")
    if error:
        return error
    label = f"L{action['path_index']}"
    k = action["train_index"]
    if type(k) is not int or not 0 <= k < len(source.metros):
        return f"train_index {k!r} is not a train of {label}, which has {len(source.metros)}"
    metro = source.metros[k]
    if getattr(metro, "relocation", None) is not None:
        return f"train {k} of {label} is already being moved"
    if metro.is_unassignment_queued:
        return f"train {k} of {label} is queued to leave; cancel_unassignment first"
    if metro.current_station is not None:
        return (
            f"train {k} of {label} is stopped at a station and cannot be picked up; "
            "move it once it has left"
        )
    s = action["to_station_index"]
    if type(s) is not int or not 0 <= s < len(host.stations):
        return f"to_station_index {s!r} is not an open station"
    if not any(station is host.stations[s] for station in target.stations):
        return f"station S{s} is not on L{action['to_path_index']}"
    direction = action.get("direction")
    if direction is not None:
        if direction not in _DIRECTIONS:
            return f"direction {direction!r} must be 'forward' or 'backward'"
        if _drop_point(target, host.stations[s], _DIRECTIONS[direction]) is None:
            return (
                f"S{s} ends L{action['to_path_index']}, so a train there cannot "
                f"leave {direction}; use the other direction or omit it"
            )
    limit = getattr(ruleset, "max_locomotives_per_line", None)
    arriving = sum(
        getattr(m, "relocation", None) is not None and m.relocation[0] is target
        for m in host.metros
    )
    if target is not source and limit is not None:
        if len(target.metros) + arriving >= limit:
            return (
                f"L{action['to_path_index']} already has {limit} locomotives "
                "(including any moving there)"
            )
    return None


def request(host: Any, action: dict) -> bool:
    if problem(host, action) is not None:
        return False
    metro = host.paths[action["path_index"]].metros[action["train_index"]]
    target = host.paths[action["to_path_index"]]
    # A queued train boards no one and stops at its next station.
    metro.is_unassignment_queued = True
    forward = _DIRECTIONS.get(action.get("direction"))
    metro.relocation = (target, host.stations[action["to_station_index"]], forward)
    return True


def _drop_point(path: Any, station: Any, forward: bool) -> int | None:
    """The segment a train at ``station`` leaves along, or None at a line's end."""

    end = "start_station" if forward else "end_station"
    for index, segment in enumerate(path.segments):
        if getattr(segment, end, None) is station:
            return index
    return None


def _approach(path: Any, station: Any, forward: bool) -> tuple[int, bool, Point]:
    """Where a train leaving ``station`` ``forward`` (or backward) is dropped: the
    segment it arrives along, its heading, and a point ``DROP_SETBACK`` short."""

    # Leaving forward means arriving forward, along the segment that ends here;
    # at the first station of a line it can only arrive backward and turn.
    for heading in (forward, not forward):
        end = "end_station" if heading else "start_station"
        for index, segment in enumerate(path.segments):
            if getattr(segment, end, None) is station:
                length = polyline_length([q.to_tuple() for q in segment.polyline])
                progress = max(0.0, 1 - min(DROP_SETBACK, length / 2) / length)
                return (
                    index,
                    heading,
                    segment.point_at_progress(progress if heading else 1 - progress),
                )
    raise ValueError("move target station is not on its line")


def settle(host: Any) -> None:
    """Empty and move each relocating train that has reached a station."""

    for source in tuple(host.paths):
        for metro in tuple(source.metros):
            relocation = getattr(metro, "relocation", None)
            if relocation is None:
                continue
            target, station, forward = relocation
            if isinstance(station, Drop):
                continue  # a drop point: drop_points.settle moves it
            if not metro.is_unassignment_queued or not any(
                path is target for path in host.paths
            ):
                # Cancelled, or the target line is gone: the train stays put.
                metro.relocation = None
                metro.is_unassignment_queued = False
                continue
            if metro.current_station is None or not any(
                s is station for s in target.stations
            ):
                continue
            PathLifecycle._alight_metro_riders(host, source, metro)
            source.metros.remove(metro)
            if forward is None or _drop_point(target, station, forward) is None:
                # No direction, or the target line changed so it no longer goes on.
                forward = _drop_point(target, station, True) is not None
            index, heading, position = _approach(target, station, forward)
            segment = target.segments[index]
            metro.relocation = None
            metro.is_unassignment_queued = False
            metro._station_service_action = None
            metro.stop_time_remaining_ms = 0
            metro.boarding_progress_ms = 0
            metro.just_arrived_and_stopped = False
            metro.current_station = None
            metro.current_segment_idx = index
            metro.current_segment = segment
            metro.is_forward = heading
            metro.position = position
            metro.speed = 0.0
            metro.path_id = target.id
            metro.shape.color = target.color
            target.metros.append(metro)
    # Drops (mm-current-9) settle in the same step, right after.
    drop_settle(host)
