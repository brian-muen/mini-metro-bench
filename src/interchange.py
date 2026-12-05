"""The weekly Interchange upgrade: per-station overcrowding threshold, 4x service, placement.

An Interchange is won from a weekly offer into ``Mediator.interchange_inventory`` and then
placed on one unlocked station by the ``place_interchange`` action.
A placed Interchange (``Station.is_interchange``) overcrowds only above
``interchange_overcrowding_threshold`` waiting passengers instead of the host's
``station_overcrowding_threshold``, holds ``interchange_station_capacity`` passengers, and
runs station service (unload / transfer / board) at ``interchange_boarding_speed_multiplier``
times the normal rate. Everything here is stateless; the state lives on the Mediator
(``interchange_inventory``) and the Station (``is_interchange``).
"""

from __future__ import annotations

from typing import Any

from config import (
    interchange_boarding_speed_multiplier,
    interchange_overcrowding_threshold,
    interchange_station_capacity,
)


def is_interchange(station: Any) -> bool:
    # `is True` so a duck-typed/mock station without the attribute is never an Interchange.
    return getattr(station, "is_interchange", False) is True


def overcrowding_threshold(host: Any, station: Any) -> int:
    """Waiting passengers a station may hold before its overcrowding timer runs."""

    if is_interchange(station):
        return interchange_overcrowding_threshold
    return host.station_overcrowding_threshold


def service_rate(station: Any) -> int:
    """Station-service speed multiplier (1 normally, 4 at an Interchange)."""

    return interchange_boarding_speed_multiplier if is_interchange(station) else 1


def eligible_station_indices(host: Any) -> list[int]:
    """Indices (into ``host.stations``) of unlocked stations still without an Interchange."""

    return [i for i, s in enumerate(host.stations) if not is_interchange(s)]


def place(host: Any, station_index: int) -> None:
    """Spend one inventory Interchange on ``host.stations[station_index]``.

    Callers validate first (``action_rejection_weekly`` explains each refusal); this only
    mutates, and raises ValueError if the preconditions were skipped.
    """

    if host.interchange_inventory <= 0:
        raise ValueError("no Interchange in inventory to place")
    stations = host.stations
    if not 0 <= station_index < len(stations) or is_interchange(
        stations[station_index]
    ):
        raise ValueError(f"station index {station_index} cannot take an Interchange")
    station = stations[station_index]
    station.is_interchange = True
    station.capacity = interchange_station_capacity
    host.interchange_inventory -= 1
