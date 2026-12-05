"""Trains and carriages dropped on a point of a line (``mm-current-9``).

A drop names a hop and how far along it, ``"to_hop_index": h``
(between stations ``h`` and ``h + 1`` of the line's station list; on a loop the last
hop closes it) and ``"at"`` from 0 to 1:

- ``move_locomotive`` picks up any train, a train stopped at a station included. It
  boards no one and unloads at its next station (at once if it is stopped at one),
  then appears at the drop point, from rest, heading to the nearer end of the hop
  (``at < 0.5`` heads back to station ``h``). A drop on the train's own hop, or the
  next one, in the direction it already travels changes nothing and is rejected.
- ``move_carriage`` sends the source train's last carriage to the train nearest the
  drop point along the line, skipping the source and any train being moved, giving up
  a carriage or leaving.
- ``assign_locomotive`` and ``attach_carriage`` take the same optional drop point: a
  new train starts there; a new carriage joins the train nearest it. Without one a
  carriage joins the train with the fewest carriages, then the least free room.
- ``unassign_locomotive``, ``cancel_unassignment`` and ``detach_carriage`` are refused:
  normal play has no way to send a train or carriage back to the toolbar.

Two limitations: a train already moving or giving up a carriage cannot be picked up,
and a train gives up only one carriage at a time; concurrent transfers are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from line_geometry import polyline_length

MOVE_TRAIN = "move_locomotive"
MOVE_CARRIAGE = "move_carriage"
REFUSED = {
    "unassign_locomotive": "a train cannot be sent back to the toolbar",
    "cancel_unassignment": "nothing is ever queued to go back to the toolbar",
    "detach_carriage": "a carriage cannot be sent back to the toolbar",
}
_DROP_KEYS = {"to_hop_index", "at"}
_TRAIN_KEYS = {"type", "path_index", "train_index", "to_path_index"} | _DROP_KEYS
_TOOLBAR_KEYS = {"type", "path_index"}


@dataclass(frozen=True)
class Drop:
    hop: int
    at: float

    @property
    def forward(self) -> bool:
        return self.at >= 0.5


def enabled(host: Any) -> bool:
    return getattr(getattr(host, "ruleset", None), "drop_points", False)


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


def _drop(path: Any, label: str, action: dict) -> tuple[Drop | None, str | None]:
    hop, at = action["to_hop_index"], action["at"]
    hops = len(path.path_segments)
    if type(hop) is not int or not 0 <= hop < hops:
        return (
            None,
            f"to_hop_index {hop!r} is not a hop of {label}, which has 0..{hops - 1}",
        )
    if type(at) not in (int, float) or not 0 <= at <= 1:
        return None, f"at {at!r} must be a number from 0 to 1 along the hop"
    return Drop(hop, float(at)), None


def _train(path: Any, label: str, key: str, index: Any) -> tuple[Any, str | None]:
    if type(index) is not int or not 0 <= index < len(path.metros):
        return (
            None,
            f"{key} {index!r} is not a train of {label}, which has {len(path.metros)}",
        )
    return path.metros[index], None


def _receiving(host: Any, metro: Any) -> bool:
    return any(
        getattr(other, "carriage_move", None) is not None
        and other.carriage_move[1] is metro
        for other in host.metros
    )


def _busy(metro: Any) -> bool:
    return (
        getattr(metro, "relocation", None) is not None
        or getattr(metro, "carriage_move", None) is not None
        or metro.is_unassignment_queued
    )


def hop_of(path: Any, metro: Any) -> int | None:
    """The hop the train is on; on the padding at a station, the one it just left."""

    for index, segment in enumerate(path.segments):
        if metro.current_segment is segment:
            if index % 2 == 0:
                return index // 2
            hop = index // 2 if metro.is_forward else index // 2 + 1
            return hop % len(path.path_segments)
    return None


def _no_op(source: Any, metro: Any, target: Any, drop: Drop) -> bool:
    """A drop on the train's own hop, or the next, in its own direction."""

    hop = hop_of(source, metro)
    if target is not source or hop is None or drop.forward != metro.is_forward:
        return False
    step = 1 if metro.is_forward else -1
    nxt = hop + step
    if source.is_looped:
        nxt %= len(source.path_segments)
    return drop.hop in (hop, nxt)


def _arrivals(host: Any, path: Any) -> int:
    return sum(
        getattr(m, "relocation", None) is not None and m.relocation[0] is path
        for m in host.metros
    )


def train_problem(host: Any, action: dict) -> str | None:
    """Why a dropped ``move_locomotive`` cannot be done now, or None."""

    if set(action) != _TRAIN_KEYS:
        return f"{MOVE_TRAIN} needs exactly the keys {', '.join(sorted(_TRAIN_KEYS))}"
    source, error = _line(host, action["path_index"], "path_index")
    if error:
        return error
    target, error = _line(host, action["to_path_index"], "to_path_index")
    if error:
        return error
    label = f"L{action['path_index']}"
    metro, error = _train(source, label, "train_index", action["train_index"])
    if error:
        return error
    name = f"train {action['train_index']} of {label}"
    if _busy(metro):
        return f"{name} is already being moved, giving up a carriage or leaving"
    if _receiving(host, metro):
        return f"{name} is waiting for a carriage; move it once the carriage joins"
    drop, error = _drop(target, f"L{action['to_path_index']}", action)
    if error:
        return error
    if _no_op(source, metro, target, drop):
        return (
            f"{name} already travels that way along that hop; in the original that "
            "drop changes nothing"
        )
    limit = getattr(host.ruleset, "max_locomotives_per_line", None)
    if target is not source and limit is not None:
        if len(target.metros) + _arrivals(host, target) >= limit:
            return f"L{action['to_path_index']} already has {limit} locomotives (including any moving there)"
    return None


def request_train(host: Any, action: dict) -> bool:
    if train_problem(host, action) is not None:
        return False
    metro = host.paths[action["path_index"]].metros[action["train_index"]]
    target = host.paths[action["to_path_index"]]
    metro.is_unassignment_queued = True  # boards no one, stops at its next station
    metro.relocation = (target, Drop(action["to_hop_index"], float(action["at"])), None)
    return True


def place(metro: Any, path: Any, drop: Drop) -> None:
    """Put ``metro`` at rest on ``path`` at ``drop``, heading to the nearer end."""

    index = 2 * drop.hop  # path.segments interleaves hops and padding
    segment = path.segments[index]
    metro._station_service_action = None
    metro.stop_time_remaining_ms = 0
    metro.boarding_progress_ms = 0
    metro.just_arrived_and_stopped = False
    metro.current_station = None
    metro.current_segment_idx = index
    metro.current_segment = segment
    metro.is_forward = drop.forward
    metro.position = segment.point_at_progress(drop.at)
    metro.speed = 0.0
    metro.path_id = path.id
    metro.shape.color = path.color


def settle(host: Any) -> None:
    """Move each dropped train that has unloaded at a station to its drop point."""

    from path_lifecycle import PathLifecycle

    for source in tuple(host.paths):
        for metro in tuple(source.metros):
            relocation = getattr(metro, "relocation", None)
            if relocation is None or not isinstance(relocation[1], Drop):
                continue
            target, drop, _ = relocation
            live = any(path is target for path in host.paths)
            if (
                not metro.is_unassignment_queued
                or not live
                or drop.hop >= len(target.path_segments)
            ):
                # Cancelled, or the target hop is gone: the train stays put.
                metro.relocation = None
                metro.is_unassignment_queued = False
                continue
            if metro.current_station is None:
                continue
            PathLifecycle._alight_metro_riders(host, source, metro)
            source.metros.remove(metro)
            metro.relocation = None
            metro.is_unassignment_queued = False
            place(metro, target, drop)
            target.metros.append(metro)


def release_held(host: Any, metro: Any) -> None:
    """Place a held train (its line removed after pickup) at its drop point."""

    relocation, metro.relocation = metro.relocation, None
    if relocation is None or not isinstance(relocation[1], Drop):
        return
    target, drop, _ = relocation
    if not any(path is target for path in host.paths):
        return  # the target line is gone too: the train returns to the toolbar
    if drop.hop >= len(target.path_segments):
        return
    place(metro, target, drop)
    target.metros.append(metro)
    host.metros.append(metro)


def _arc_position(path: Any, index: int, progress: float) -> tuple[float, float]:
    lengths = [
        polyline_length([p.to_tuple() for p in segment.polyline])
        for segment in path.segments
    ]
    return sum(lengths[:index]) + progress * lengths[index], sum(lengths)


def nearest_train(host: Any, path: Any, drop: Drop, exclude: Any = None) -> Any:
    """The train on ``path`` nearest ``drop`` along the line, or None."""

    here, total = _arc_position(path, 2 * drop.hop, drop.at)
    best, best_gap = None, None
    for metro in path.metros:
        if metro is exclude or _busy(metro):
            continue
        index = path.segments.index(metro.current_segment)
        there, _ = _arc_position(
            path, index, metro.current_segment.progress_of(metro.position)
        )
        gap = abs(here - there)
        if path.is_looped:
            gap = min(gap, total - gap)
        if best_gap is None or gap < best_gap:
            best, best_gap = metro, gap
    return best


def carriage_problem(host: Any, action: dict) -> str | None:
    """Why a dropped ``move_carriage`` cannot be done now, or None."""

    if set(action) != _TRAIN_KEYS:
        return (
            f"{MOVE_CARRIAGE} needs exactly the keys {', '.join(sorted(_TRAIN_KEYS))}"
        )
    source, error = _line(host, action["path_index"], "path_index")
    if error:
        return error
    target, error = _line(host, action["to_path_index"], "to_path_index")
    if error:
        return error
    label = f"L{action['path_index']}"
    metro, error = _train(source, label, "train_index", action["train_index"])
    if error:
        return error
    name = f"train {action['train_index']} of {label}"
    if not metro.carriages:
        return f"{name} has no carriage to move"
    if _busy(metro):
        return f"{name} is already being moved, giving up a carriage or leaving"
    if _receiving(host, metro):
        return f"{name} is waiting for a carriage; move one once it has joined"
    drop, error = _drop(target, f"L{action['to_path_index']}", action)
    if error:
        return error
    if nearest_train(host, target, drop, exclude=metro) is None:
        return f"L{action['to_path_index']} has no other train free to take a carriage"
    return None


def request_carriage(host: Any, action: dict) -> bool:
    if carriage_problem(host, action) is not None:
        return False
    source = host.paths[action["path_index"]].metros[action["train_index"]]
    target_path = host.paths[action["to_path_index"]]
    drop = Drop(action["to_hop_index"], float(action["at"]))
    target = nearest_train(host, target_path, drop, exclude=source)
    source.carriage_move = (source.carriages[-1], target)
    return True


def toolbar_problem(host: Any, action: dict) -> str | None:
    """Why a drop point on ``assign_locomotive``/``attach_carriage`` is malformed."""

    keys = set(action)
    if keys != _TOOLBAR_KEYS and keys != _TOOLBAR_KEYS | _DROP_KEYS:
        return (
            f"{action['type']} takes path_index and optionally both to_hop_index "
            "and at (a drop point)"
        )
    path, error = _line(host, action["path_index"], "path_index")
    if error or keys == _TOOLBAR_KEYS:
        return error
    _, error = _drop(path, f"L{action['path_index']}", action)
    return error


def apply_toolbar(host: Any, action: dict) -> bool:
    if toolbar_problem(host, action) is not None:
        return False
    path = host.paths[action["path_index"]]
    drop = None
    if "at" in action:
        drop = Drop(action["to_hop_index"], float(action["at"]))
    if action["type"] == "assign_locomotive":
        if not host.assign_locomotive(path):
            return False
        if drop is not None:
            place(path.metros[-1], path, drop)
        return True
    prefer = None if drop is None else nearest_train(host, path, drop)
    if drop is not None and prefer is None:
        return False
    from entity.carriage import Carriage

    return host._carriage_fleet.attach(
        host,
        path,
        get_carriage_factory=lambda: Carriage,
        reconcile_station_service=host._reconcile_station_service,
        prefer=prefer,
    )
