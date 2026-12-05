"""Reuse a station-service answer while the oracle's inputs are unchanged.

``pure_service_action`` restores every write it makes, so a second call with
the same inputs returns the same action and leaves the same game state. The
remembered action, and the remembered next-station stop answer, are kept
beside the metro, not on it, so a checkpoint does not record them. A replaced
boarding search, or an input this key cannot name, runs the oracle.
"""

from __future__ import annotations

from typing import Any
from weakref import WeakKeyDictionary

from service_oracle_guard import boarding_search_is_shipped

_MISSING = object()
_KEYS: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_ACTIONS: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_STOP_KEYS: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_STOP_ANSWERS: WeakKeyDictionary[Any, bool] = WeakKeyDictionary()


def cached_service_action(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
) -> tuple[bool, Any, Any]:
    """``(hit, action, key)``. A hit's action is what the oracle would return."""

    key = _input_key(host, metro, station, station_nodes_dict)
    if key is None:
        _forget(metro)
        return False, None, None
    try:
        stored_key = _KEYS.get(metro, _MISSING)
        stored_action = _ACTIONS.get(metro, _MISSING)
    except TypeError:
        return False, None, None
    if stored_key is _MISSING or stored_key != key:
        return False, None, key
    if getattr(metro, "_station_service_action", _MISSING) is not stored_action:
        return False, None, key
    return True, stored_action, key


def remember_service_action(metro: Any, key: Any, action: Any) -> None:
    """Remember ``action`` as the oracle's answer for ``key``, built before the call."""

    if key is None:
        _forget(metro)
        return
    try:
        _KEYS[metro] = key
        _ACTIONS[metro] = action
    except TypeError:
        return


def cached_stop_answer(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
) -> tuple[bool, bool, Any]:
    """``(hit, would_stop, key)`` for the next station, from the same inputs."""

    key = _input_key(host, metro, station, station_nodes_dict)
    if key is None:
        _forget_stop(metro)
        return False, False, None
    try:
        stored_key = _STOP_KEYS.get(metro, _MISSING)
        stored = _STOP_ANSWERS.get(metro, _MISSING)
    except TypeError:
        return False, False, None
    if stored_key is _MISSING or stored_key != key or type(stored) is not bool:
        return False, False, key
    return True, stored, key


def remember_stop_answer(metro: Any, key: Any, answer: bool) -> None:
    """Remember whether the next station wanted a stop, for ``key``."""

    if key is None or type(answer) is not bool:
        _forget_stop(metro)
        return
    try:
        _STOP_KEYS[metro] = key
        _STOP_ANSWERS[metro] = answer
    except TypeError:
        return


def _forget(metro: Any) -> None:
    try:
        _KEYS.pop(metro, None)
        _ACTIONS.pop(metro, None)
    except TypeError:
        return


def _forget_stop(metro: Any) -> None:
    try:
        _STOP_KEYS.pop(metro, None)
        _STOP_ANSWERS.pop(metro, None)
    except TypeError:
        return


_DRAWS: WeakKeyDictionary[Any, int] = WeakKeyDictionary()
_TRACKED: WeakKeyDictionary[Any, bool] = WeakKeyDictionary()
# id(state tuple) -> draw count at the getstate that produced it. The tuple is
# alive until setstate, so the id cannot be reused in between. An unknown
# setstate bumps the count and cannot collide with a saved answer.
_DRAW_AT_STATE: dict[int, int] = {}


def _draw_count(rng: Any) -> int | None:
    """Draws since tracking started, or None if this generator cannot be tracked.

    Copying the MT19937 state is most of a repeated question. ``random`` and
    ``getrandbits`` bump a counter, and ``setstate`` of a state just read here
    puts that counter back, which is the oracle restoring a shuffle.
    """

    try:
        if _TRACKED.get(rng):
            return _DRAWS.get(rng)
        raw_random = rng.random
        raw_bits = rng.getrandbits
        raw_get = rng.getstate
        raw_set = rng.setstate
    except AttributeError, TypeError:
        return None
    if not all(callable(fn) for fn in (raw_random, raw_bits, raw_get, raw_set)):
        return None

    def random() -> float:
        _DRAWS[rng] = _DRAWS[rng] + 1
        return raw_random()

    def getrandbits(n: int) -> int:
        _DRAWS[rng] = _DRAWS[rng] + 1
        return raw_bits(n)

    def getstate() -> Any:
        state = raw_get()
        _DRAW_AT_STATE[id(state)] = _DRAWS[rng]
        return state

    def setstate(state: Any) -> None:
        raw_set(state)
        restored = _DRAW_AT_STATE.pop(id(state), None)
        _DRAWS[rng] = _DRAWS[rng] + 1 if restored is None else restored

    rng.random = random
    rng.getrandbits = getrandbits
    rng.getstate = getstate
    rng.setstate = setstate
    _TRACKED[rng] = True
    _DRAWS[rng] = 0
    return 0


def _input_key(
    host: Any,
    metro: Any,
    station: Any,
    station_nodes_dict: dict[Any, Any],
) -> tuple[Any, ...] | None:
    """Identity of everything the shipped oracle reads, or None to run it."""

    if getattr(getattr(host, "ruleset", None), "time_routing", False):
        return None  # the answer depends on every train's timetable (time_routing)
    if not boarding_search_is_shipped(host):
        return None
    try:
        node = station_nodes_dict[station]
        queued = metro.is_unassignment_queued
        station_room = station.has_room()
        metro_room = metro.has_room()
        rng = host.context.python_random
        draws = _draw_count(rng)
        if (
            type(queued) is not bool
            or type(station_room) is not bool
            or type(metro_room) is not bool
            or type(draws) is not int
        ):
            return None
        return (
            id(node),
            metro.path_id,
            queued,
            station_room,
            metro_room,
            station.shape.type,
            _holders(metro.passengers, host.travel_plans),
            _holders(station.passengers, host.travel_plans),
            draws,
        )
    except AttributeError, KeyError, TypeError:
        return None


def _holders(passengers: Any, plans: Any) -> tuple[Any, ...]:
    rows = []
    for passenger in passengers:
        plan = plans.get(passenger)
        if plan is None:
            rows.append((id(passenger), passenger.destination_shape.type, None))
            continue
        nodes = plan.node_path
        if type(nodes) is not list:
            raise TypeError("a travel plan's node path is not a list")
        rows.append(
            (
                id(passenger),
                passenger.destination_shape.type,
                None if plan.next_path is None else id(plan.next_path),
                plan.next_station_idx,
                tuple(id(node) for node in nodes),
                tuple(id(node.station) for node in nodes),
            )
        )
    return tuple(rows)
