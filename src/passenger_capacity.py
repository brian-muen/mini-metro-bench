"""Pure station-service selection and fractional timer reconciliation."""

from __future__ import annotations

import sys
from copy import deepcopy
from typing import Any, Iterable, Iterator

from numpy.random import PCG64

from accel import same_objects
from service_oracle_guard import (
    boarding_search_is_shipped,
    restore_rider_stations,
    saved_rider_stations,
)
from service_reuse import cached_service_action, remember_service_action

DESTINATION = "destination"
TRANSFER = "transfer"
BOARD = "board"

_MISSING = object()
_PLAN_FIELDS = ("next_path", "next_station", "next_station_idx")


def same_service_action(left: Any, right: Any) -> bool:
    return (
        isinstance(left, tuple)
        and isinstance(right, tuple)
        and len(left) == len(right) == 2
        and left[0] == right[0]
        and left[1] is right[1]
    )


def next_service_action(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
    *,
    mutate_travel_plans: bool,
) -> tuple[str, Any] | None:
    """Resolve one executable identity in canonical service priority."""

    destination, transfer = host.get_unloading_candidates_for_metro(metro, station)
    if destination:
        return (DESTINATION, destination[0])
    if transfer and station.has_room():
        return (TRANSFER, transfer[0])
    if not host.can_board_at_station(metro, station) or not metro.has_room():
        return None
    boarding = host.get_boarding_candidates_for_metro(
        metro,
        station,
        station_nodes_dict,
        mutate_travel_plans=mutate_travel_plans,
    )
    if boarding:
        return (BOARD, boarding[0])
    return None


def _queried_plans(mapping: dict[Any, Any], metro: Any, station: Any) -> Iterator[Any]:
    """Plans of the riders the oracle reads: aboard ``metro`` and waiting at ``station``.

    The oracle writes no other plan: its only plan write is
    ``TravelPlan.get_next_station`` on riders aboard (unloading and can-board
    checks), and boarding builds fresh plans it never stores.
    """

    for holder in (metro, station):
        passengers = getattr(holder, "passengers", None)
        if not isinstance(passengers, list):
            continue
        for passenger in passengers:
            plan = mapping.get(passenger)
            if plan is not None:
                yield plan


def _plan_snapshot(plans_to_save: Iterable[Any]) -> tuple[Any, ...]:
    plans = []
    seen: set[int] = set()
    # Looked up, not imported: this module stays free of entity/pygame imports,
    # and no TravelPlan can exist before travel_plan is loaded.
    travel_plan_module = sys.modules.get("travel_plan")
    travel_plan = getattr(travel_plan_module, "TravelPlan", None)
    for plan in plans_to_save:
        if id(plan) in seen:
            continue
        seen.add(id(plan))
        if travel_plan is not None and type(plan) is travel_plan:
            # One __dict__ copy both shows cheaply that a query left the plan
            # alone and holds the fields the field-level restore puts back.
            node_path = plan.__dict__.get("node_path", _MISSING)
            nodes = tuple(node_path) if isinstance(node_path, list) else _MISSING
            plans.append((plan, dict(plan.__dict__), node_path, nodes))
            continue
        fields = tuple(
            (name, hasattr(plan, name), getattr(plan, name, _MISSING))
            for name in _PLAN_FIELDS
        )
        node_path = getattr(plan, "node_path", _MISSING)
        nodes = tuple(node_path) if isinstance(node_path, list) else _MISSING
        plans.append((plan, fields, node_path, nodes))
    return tuple(plans)


def _holder_snapshot(host: Any, metro: Any, station: Any) -> tuple[Any, ...]:
    # The oracle moves no rider; the three lists it reads are kept as a guard.
    holders = (host, station, metro)
    result = []
    seen: set[int] = set()
    for holder in holders:
        passengers = getattr(holder, "passengers", _MISSING)
        if not isinstance(passengers, list) or id(passengers) in seen:
            continue
        seen.add(id(passengers))
        result.append((holder, passengers, tuple(passengers)))
    return tuple(result)


class _FirstUseSaver:
    """Stands in for ``context.python_random`` while the oracle runs.

    ``Random.getstate`` costs more than most queries, and few queries draw, so
    the real generator's state is saved on the first attribute read through
    this stand-in and restored only then. Every draw reads the generator from
    ``context.python_random`` at call time; nothing keeps its own reference.
    """

    __slots__ = ("rng", "state")

    def __init__(self, rng: Any) -> None:
        self.rng = rng
        self.state: Any = _MISSING

    def __getattr__(self, name: str) -> Any:
        if self.state is _MISSING:
            self.state = self.rng.getstate()
        return getattr(self.rng, name)


def _query_snapshot(host: Any, metro: Any, station: Any) -> dict[str, Any]:
    mapping = host.travel_plans
    context = getattr(host, "context", None)
    python_random = getattr(context, "python_random", None)
    numpy_random = getattr(context, "numpy_random", None)
    bit_generator = getattr(numpy_random, "bit_generator", None)
    if bit_generator is None:
        numpy_state = _MISSING
    elif type(bit_generator) is PCG64:
        # PCG64.state builds a fresh dict of ints on every read and its setter
        # copies the ints out, so neither side needs a deep copy.
        numpy_state = bit_generator.state
    else:
        numpy_state = deepcopy(bit_generator.state)
    snapshot = {
        "mapping": mapping,
        "keys": tuple(mapping),
        "values": tuple(mapping.values()),
        "plans": _plan_snapshot(_queried_plans(mapping, metro, station)),
        "holders": _holder_snapshot(host, metro, station),
        "context": context,
        "python_saver": _MISSING,
        "bit_generator": bit_generator,
        "numpy_state": numpy_state,
    }
    # Installed last: nothing after it can raise and leave the stand-in behind.
    if type(python_random) is _FirstUseSaver or callable(
        getattr(python_random, "getstate", None)
    ):
        snapshot["python_saver"] = _FirstUseSaver(python_random)
        context.python_random = snapshot["python_saver"]
    return snapshot


def _rng_snapshot(host: Any) -> dict[str, Any]:
    """The seeded RNG, for a boarding search the guard has shown writes nothing else."""

    context = getattr(host, "context", None)
    python_random = getattr(context, "python_random", None)
    snapshot: dict[str, Any] = {"context": context, "python_saver": _MISSING}
    if type(python_random) is _FirstUseSaver or callable(
        getattr(python_random, "getstate", None)
    ):
        snapshot["python_saver"] = _FirstUseSaver(python_random)
        context.python_random = snapshot["python_saver"]
    return snapshot


def _restore_rng(snapshot: dict[str, Any]) -> None:
    saver = snapshot["python_saver"]
    if saver is _MISSING:
        return
    snapshot["context"].python_random = saver.rng
    if saver.state is not _MISSING:
        saver.rng.setstate(saver.state)


def _unchanged_plan(
    plan: Any, saved: dict[str, Any], node_path: Any, nodes: Any
) -> bool:
    """Whether the field restore would be a no-op on this TravelPlan.

    ``same_objects`` compares by identity, not ``==``: an equal but different
    object must still be put back. Lengths are checked first because it stops
    at the shorter sequence.
    """

    state = plan.__dict__
    return (
        len(state) == len(saved)
        and same_objects(state, tuple(saved))
        and same_objects(state.values(), tuple(saved.values()))
        and (
            node_path is _MISSING
            or (
                isinstance(node_path, list)
                and len(node_path) == len(nodes)
                and same_objects(node_path, nodes)
            )
        )
    )


def _restore_query(host: Any, snapshot: dict[str, Any]) -> None:
    saver = snapshot["python_saver"]
    if saver is not _MISSING:
        # Put the generator back before anything can raise; its state is
        # restored below, where the eager restore set it.
        snapshot["context"].python_random = saver.rng
    mapping = snapshot["mapping"]
    host.travel_plans = mapping
    keys, values = snapshot["keys"], snapshot["values"]
    # A rebuild of an unchanged mapping is a no-op that re-hashes every
    # passenger key, so the mapping is rebuilt only when the query changed it.
    if not (
        len(mapping) == len(keys)
        and same_objects(mapping, keys)
        and same_objects(mapping.values(), values)
    ):
        dict.clear(mapping)
        dict.update(mapping, zip(keys, values))
    for plan, fields, node_path, nodes in snapshot["plans"]:
        if type(fields) is dict:
            if _unchanged_plan(plan, fields, node_path, nodes):
                continue
            fields = tuple(
                (name, name in fields, fields.get(name, _MISSING))
                for name in _PLAN_FIELDS
            )
        for name, existed, value in fields:
            if existed:
                setattr(plan, name, value)
            else:
                try:
                    delattr(plan, name)
                except AttributeError:
                    pass
        if node_path is not _MISSING:
            plan.node_path = node_path
            list.clear(node_path)
            list.extend(node_path, nodes)
    for holder, passengers, contents in snapshot["holders"]:
        holder.passengers = passengers
        if not (
            len(passengers) == len(contents) and same_objects(passengers, contents)
        ):
            list.clear(passengers)
            list.extend(passengers, contents)
    if saver is not _MISSING and saver.state is not _MISSING:
        saver.rng.setstate(saver.state)
    if snapshot["numpy_state"] is not _MISSING:
        bit_generator = snapshot["bit_generator"]
        state = snapshot["numpy_state"]
        bit_generator.state = state if type(bit_generator) is PCG64 else deepcopy(state)


def pure_service_action(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
) -> tuple[str, Any] | None:
    """Run the live oracle and restore every plan, holder, and seeded RNG effect.

    Only state the oracle can write is saved: the plan mapping, the plans of
    riders aboard ``metro`` or waiting at ``station``, those passenger lists,
    and both seeded RNGs (boarding shuffles destination stations). Running the
    shipped code, the steps before the boarding search write only riders'
    ``next_station`` fields, and the shipped boarding search writes only the
    seeded RNG (plus route memos, which are not restored), so that search saves
    the RNG alone and stops at the first boarder. Later riders are not searched.
    The live search still walks every candidate and stores each new plan.
    Anything else snapshots the whole query.
    """

    saved = saved_rider_stations(host, metro, station, next_service_action)
    if saved is None:
        return _snapshotted_service_action(host, metro, station, station_nodes_dict)
    try:
        # next_service_action's steps, calling the same methods in the same order.
        destination, transfer = host.get_unloading_candidates_for_metro(metro, station)
        if destination:
            return (DESTINATION, destination[0])
        if transfer and station.has_room():
            return (TRANSFER, transfer[0])
        if not host.can_board_at_station(metro, station) or not metro.has_room():
            return None
        if boarding_search_is_shipped(host):
            snapshot = _rng_snapshot(host)

            def restore(saved: dict[str, Any]) -> None:
                _restore_rng(saved)

            def search() -> list[Any]:
                # Same queued refusal as the public method, then the shipped
                # search stopped at the first boarder. A replaced public method
                # is not shipped, so it still runs on the snapshot path below.
                if metro.is_unassignment_queued:
                    return []
                return host._passenger_flow.get_boarding_candidates_for_metro(
                    host,
                    metro,
                    station,
                    station_nodes_dict,
                    False,
                    get_boarding_iterator=lambda: host._router.iter_boarding_candidates,
                    first_only=True,
                )

        else:
            snapshot = _query_snapshot(host, metro, station)

            def restore(saved: dict[str, Any]) -> None:
                _restore_query(host, saved)

            def search() -> list[Any]:
                return host.get_boarding_candidates_for_metro(
                    metro,
                    station,
                    station_nodes_dict,
                    mutate_travel_plans=False,
                )

        try:
            boarding = search()
        finally:
            restore(snapshot)
        if boarding:
            return (BOARD, boarding[0])
        return None
    finally:
        restore_rider_stations(saved)


def _snapshotted_service_action(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
) -> tuple[str, Any] | None:
    snapshot = _query_snapshot(host, metro, station)
    try:
        return next_service_action(
            host,
            metro,
            station,
            station_nodes_dict,
            mutate_travel_plans=False,
        )
    finally:
        _restore_query(host, snapshot)


def _real_station_stop(path: Any, metro: Any) -> Any | None:
    station = getattr(metro, "current_station", None)
    if station is None:
        return None
    stations = getattr(path, "stations", ())
    if any(station is candidate for candidate in stations):
        return station
    return None


def _plan_alight_station(plan: Any) -> Any | None:
    node_path = getattr(plan, "node_path", None)
    index = getattr(plan, "next_station_idx", 0)
    if not isinstance(node_path, list) or not node_path:
        return None
    if type(index) is not int or not 0 <= index < len(node_path):
        return None
    return getattr(node_path[index], "station", None)


def _stranded_riders(host: Any, path: Any, metro: Any, station: Any) -> list[Any]:
    """Riders matching the D-024 drain sub-cases, in exact holder order."""

    stranded = []
    for rider in metro.passengers:
        plan = host.travel_plans.get(rider)
        if plan is None:
            stranded.append(rider)
            continue
        alight = _plan_alight_station(plan)
        # An alight on the stop itself is blocked only by station capacity
        # (the oracle is quiet); any alight off this line can never execute.
        if alight is station or not any(
            alight is candidate for candidate in getattr(path, "stations", ())
        ):
            stranded.append(rider)
    return stranded


def drain_queued_returns(host: Any, *, build_graph: Any) -> None:
    """Force-alight riders stuck aboard queued Metros when the oracle is quiet.

    Ordinary destination/transfer service always runs first through the
    unchanged oracle; the batch fires only when the pure oracle resolves no
    executable action while riders remain, under the D-024 overflow-permitted
    placement. The queued stop-override's ``None`` service cache is untouched.
    """

    candidates = []
    for path in getattr(host, "paths", ()):
        for metro in getattr(path, "metros", ()):
            if getattr(metro, "is_unassignment_queued", False) is not True:
                continue
            riders = getattr(metro, "passengers", None)
            if not isinstance(riders, list) or not riders:
                continue
            station = _real_station_stop(path, metro)
            remaining = getattr(metro, "stop_time_remaining_ms", 0)
            if station is not None and not (type(remaining) is int and remaining > 0):
                candidates.append((path, metro, station))
    if not candidates:
        return
    station_nodes_dict = build_graph()
    for path, metro, station in candidates:
        if pure_service_action(host, metro, station, station_nodes_dict) is not None:
            continue
        for rider in _stranded_riders(host, path, metro, station):
            metro.passengers.remove(rider)
            station.passengers.append(rider)
            host.travel_plans.pop(rider, None)
            rider.wait_ms = 0


def reconcile_service_action(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
) -> tuple[str, Any] | None:
    """Bind the pure current action, preserving only an exact identity fraction.

    The same action is reused without the oracle while the station, the riders,
    their plans, the graph node and the seeded RNG are unchanged.
    """

    hit, action, key = cached_service_action(host, metro, station, station_nodes_dict)
    if not hit:
        action = pure_service_action(host, metro, station, station_nodes_dict)
        remember_service_action(metro, key, action)
    current = getattr(metro, "_station_service_action", None)
    if action is None:
        metro._station_service_action = None
        metro.stop_time_remaining_ms = 0
        metro.boarding_progress_ms = 0
        return None
    if not same_service_action(current, action):
        metro.boarding_progress_ms = 0
    interval = metro.boarding_time_per_passenger_ms
    progress = metro.boarding_progress_ms
    if type(interval) is not int or interval <= 0:
        raise ValueError("boarding interval must be a positive integer")
    if type(progress) is not int or not 0 <= progress < interval:
        progress = 0
        metro.boarding_progress_ms = 0
    metro._station_service_action = action
    metro.stop_time_remaining_ms = interval - progress
    metro.speed = 0
    return action
