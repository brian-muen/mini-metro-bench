"""Replay-only capture of mm7--mm12 state absent from ordinary save files.

This supplements, rather than changes, the save format. Older presets add no fields.
References use entity IDs and are normalized by state_digest's existing ordinal pass.
"""

from types import SimpleNamespace

from save_game import (
    _metro_records,
    _passenger_records,
    _path_records,
    _travel_plan_records,
)


def _motion(metro):
    record = _metro_records(SimpleNamespace(metros=[metro]))[0]
    relocation = getattr(metro, "relocation", None)
    if relocation is not None:
        path, destination, forward = relocation
        if hasattr(destination, "hop"):
            destination = {"hop": destination.hop, "at": destination.at}
        else:
            destination = {"station": destination.id}
        record["relocation"] = [path.id, destination, forward]
    move = getattr(metro, "carriage_move", None)
    if move is not None:
        record["carriageMove"] = [move[0].id, move[1].id]
    record["speedCap"] = getattr(metro, "speed_cap", None)
    return record


def _route(path, station_ids):
    record = _path_records(SimpleNamespace(paths=[path]))[0]
    record["geometry"] = path.line_geometry
    record["hopCorners"] = [
        [[station_ids[item] for item in key], value]
        for key, value in path.hop_corners.items()
    ]
    record["segments"] = [
        [[point.left, point.top] for point in segment.polyline]
        for segment in path.segments
    ]
    return record


def original_state(host):
    ruleset = getattr(host, "ruleset", None)
    if not getattr(ruleset, "held_line_removal", False):
        return {}
    held = list(getattr(host, "_held_trains", ()))
    paths = list(host.paths)
    for path, _metro in held:
        if all(other is not path for other in paths):
            paths.append(path)
    # Keep held riders and their plans: ordinary saves intentionally omit them.
    passengers = [rider for _path, metro in held for rider in metro.passengers]
    plans = {
        rider: plan
        for rider, plan in host.travel_plans.items()
        if any(rider is p for p in passengers)
    }
    return {
        "originalRulesState": {
            "contract": "mm7-replay-v1",
            "ruleset": ruleset.name,
            "checkedHour": getattr(host, "overcrowding_checked_hour", None),
            "overcrowding": [
                [
                    station.id,
                    getattr(station, "overcrowding_active", False),
                    getattr(station, "overcrowding_grace_ms", 2000),
                ]
                for station in host.all_stations
            ],
            "routes": [
                _route(path, {id(s): s.id for s in host.all_stations}) for path in paths
            ],
            "trains": [_motion(metro) for metro in host.metros],
            "held": [[path.id, _motion(metro)] for path, metro in held],
            "heldPassengers": _passenger_records(
                SimpleNamespace(passengers=passengers)
            ),
            "heldPlans": _travel_plan_records(
                SimpleNamespace(paths=paths, travel_plans=plans)
            ),
        }
    }
