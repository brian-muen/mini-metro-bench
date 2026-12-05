"""Drag a carriage from one train to another (``mm-current-7``).

Action ``{"type": "move_carriage", "path_index": i, "train_index": k,
"to_path_index": j, "to_train_index": m}``: the rearmost carriage of train ``k`` of
line ``i`` moves to train ``m`` of line ``j``. The
rearmost carriage is taken whichever one is touched; its train is then forced to
stop at its next station, where the riders who no longer fit get off (one at its
destination is delivered, the rest wait there); only then does the carriage join
the target train, which carries nothing extra until it does. Rider selection is
an approximation: the last to board leave, rather than tracking carriage occupancy.
"""

from __future__ import annotations

from typing import Any

ACTION = "move_carriage"
_KEYS = {"type", "path_index", "train_index", "to_path_index", "to_train_index"}


def enabled(host: Any) -> bool:
    return getattr(getattr(host, "ruleset", None), "carriage_moves", False)


def _train(host: Any, line_key: str, train_key: str, action: dict) -> tuple:
    index = action[line_key]
    paths = host.paths
    if type(index) is not int or not 0 <= index < len(paths):
        names = (
            "there are no lines" if not paths else f"lines are L0..L{len(paths) - 1}"
        )
        return None, f"{line_key} {index!r} is not a line; {names}"
    path = paths[index]
    k = action[train_key]
    if type(k) is not int or not 0 <= k < len(path.metros):
        return None, (
            f"{train_key} {k!r} is not a train of L{index}, which has "
            f"{len(path.metros)}"
        )
    return path.metros[k], None


def problem(host: Any, action: dict) -> str | None:
    """Why ``action`` cannot move a carriage now, or None when it can."""

    if not enabled(host):
        ruleset = getattr(host, "ruleset", None)
        return (
            f"{ACTION} is not part of rules preset {getattr(ruleset, 'name', None)!r}; "
            "use detach_carriage and then attach_carriage"
        )
    if set(action) != _KEYS:
        return f"{ACTION} needs exactly the keys {', '.join(sorted(_KEYS))}"
    source, error = _train(host, "path_index", "train_index", action)
    if error:
        return error
    target, error = _train(host, "to_path_index", "to_train_index", action)
    if error:
        return error
    label = f"train {action['train_index']} of L{action['path_index']}"
    if target is source:
        return f"{label} cannot give a carriage to itself; pick another train"
    if not source.carriages:
        return f"{label} has no carriage to move"
    if getattr(source, "carriage_move", None) is not None:
        return f"{label} is already moving a carriage; wait for its next stop"
    if getattr(source, "relocation", None) is not None:
        return f"{label} is being moved to another line; move its carriage after"
    return None


def request(host: Any, action: dict) -> bool:
    if problem(host, action) is not None:
        return False
    source = host.paths[action["path_index"]].metros[action["train_index"]]
    target = host.paths[action["to_path_index"]].metros[action["to_train_index"]]
    source.carriage_move = (source.carriages[-1], target)
    return True


def forced_stop(metro: Any) -> bool:
    """A train giving up a carriage stops at its next station."""

    return getattr(metro, "carriage_move", None) is not None


def _alight_overflow(host: Any, metro: Any, capacity: int) -> None:
    from path_lifecycle import _credit_delivery, _destination_matches

    station = metro.current_station
    while len(metro.passengers) > capacity:
        rider = metro.passengers.pop()
        host.travel_plans.pop(rider, None)
        if _destination_matches(station, rider):
            rider.is_at_destination = True
            if rider in host.passengers:
                host.passengers.remove(rider)
            _credit_delivery(host)
        else:
            station.passengers.append(rider)
            rider.wait_ms = 0


def settle(host: Any) -> None:
    """Hand over each moving carriage whose train has reached a station."""

    live = {id(metro) for path in host.paths for metro in path.metros}
    for path in host.paths:
        for metro in path.metros:
            move = getattr(metro, "carriage_move", None)
            if move is None:
                continue
            carriage, target = move
            if id(target) not in live or carriage not in metro.carriages:
                metro.carriage_move = None  # the target train is gone: keep it
                continue
            if metro.current_station is None:
                continue
            _alight_overflow(host, metro, metro.capacity - carriage.capacity)
            metro.carriages.remove(carriage)
            target.carriages.append(carriage)
            metro.carriage_move = None
            reconcile = getattr(host, "_reconcile_station_service", None)
            for train in (metro, target):
                if callable(reconcile) and train.current_station is not None:
                    reconcile(train)
