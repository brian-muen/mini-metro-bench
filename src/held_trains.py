"""Trains of a removed line that finish their run (``mm-current-7``).

Removing a line returns its slot at
once, but each running train keeps its riders, boards no one, stops at its next
station whatever the geometry, and lets every rider off there (one at its
destination is delivered, the rest wait). Only then do its locomotive and carriages
return to the inventory. A train already stopped at a station unloads at once, as the
ordinary removal does.

The line leaves ``host.paths`` immediately, so line indices, routing and the fleet's
ownership invariants see it gone; a held train lives here with its detached line,
outside ``host.metros``, and ``held_locomotives``/``held_carriages`` keep its units
out of the spare counts. Not drawn, not saved: a save or checkpoint taken while a
train is held does not include it.
"""

from __future__ import annotations

from typing import Any


def _held(host: Any) -> list[tuple[Any, Any]]:
    held = getattr(host, "_held_trains", None)
    if held is None:
        held = host._held_trains = []
    return held


def enabled(host: Any) -> bool:
    return getattr(getattr(host, "ruleset", None), "held_line_removal", False)


def hold(host: Any, path: Any) -> list[tuple[Any, Any]]:
    """Take ``path``'s running trains out of the removal, keeping their riders."""

    if not enabled(host):
        return []
    taken = []
    for metro in list(path.metros):
        if metro.current_station is None and metro.current_segment is not None:
            path.metros.remove(metro)
            if metro in host.metros:
                host.metros.remove(metro)
            metro.is_unassignment_queued = False
            taken.append((path, metro))
    _held(host).extend(taken)
    return taken


def forget(host: Any, taken: list[tuple[Any, Any]]) -> None:
    """Undo ``hold`` after a removal that failed and restored the line."""

    held = _held(host)
    for entry in taken:
        if entry in held:
            held.remove(entry)


def held_riders(host: Any) -> set[int]:
    """``id``s of the passengers aboard held trains, which a save leaves out with the
    trains themselves; they rejoin it when they get off at the next station."""

    held = getattr(host, "_held_trains", None) or ()
    return {id(rider) for _, metro in held for rider in metro.passengers}


def spare_locomotives(host: Any) -> int:
    """Unassigned locomotives: neither on a line nor held on a removed one."""

    held = getattr(host, "_held_trains", None) or ()
    return max(0, host.num_metros - len(host.metros) - len(held))


def spare_carriages(host: Any) -> int:
    """Unassigned carriages: neither on a line's train nor on a held train."""

    held = getattr(host, "_held_trains", None) or ()
    on_held = sum(len(metro.carriages) for _, metro in held)
    return max(0, host.num_carriages - host.assigned_carriages - on_held)


def tick(host: Any, dt_ms: float) -> None:
    """Drive each held train to its next station, then unload and release it."""

    held = getattr(host, "_held_trains", None)
    if not held:
        return
    from path_lifecycle import PathLifecycle

    for entry in list(held):
        path, metro = entry
        metro.speed_cap = (
            None  # its line is gone: no crossing slowdown (crossing_slowdown)
        )
        path.move_metro(metro, dt_ms, should_stop_at_next_station=True)
        if metro.current_station is None:
            continue
        PathLifecycle._alight_metro_riders(host, path, metro)
        metro.speed = 0.0
        held.remove(entry)
        if getattr(metro, "relocation", None) is not None:
            import drop_points

            # Picked up before its line went: it still goes to its drop point.
            drop_points.release_held(host, metro)
