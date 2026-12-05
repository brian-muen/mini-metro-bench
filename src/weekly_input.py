"""Programmatic weekly-upgrade actions: ``choose_offer`` and ``place_interchange``.

Dependency-light validation and dispatch in the shape of ``fleet_input.FleetInput``:
``Mediator.apply_action`` keeps its plain bool contract, a malformed or impossible action
returns False without mutating anything, and ``action_rejection_weekly`` explains why.

- ``{"type": "choose_offer", "offer_index": i}`` resolves the held week boundary by taking
  ``current_offers[i]`` (and resumes the simulation).
- ``{"type": "place_interchange", "station_index": s}`` spends one banked Interchange on
  ``stations[s]``.
"""

from __future__ import annotations

from typing import Any

import interchange

WEEKLY_ACTION_TYPES = ("choose_offer", "place_interchange")


def chosen_offer(host: Any, action: dict[str, Any]) -> Any | None:
    """The pending offer ``action`` selects, or None if there is none to select."""

    if getattr(host, "week_calendar", False) is not True:
        return None
    if not getattr(host, "is_week_boundary_pending", False):
        return None
    index = action.get("offer_index")
    offers = host.current_offers
    if type(index) is not int or not 0 <= index < len(offers):
        return None
    return offers[index]


def placement_station_index(host: Any, action: dict[str, Any]) -> int | None:
    """The station index ``action`` may place an Interchange on, or None."""

    index = action.get("station_index")
    stations = getattr(host, "stations", ())
    if type(index) is not int or not 0 <= index < len(stations):
        return None
    banked = getattr(host, "interchange_inventory", 0)
    if type(banked) is not int or banked <= 0:
        return None
    if interchange.is_interchange(stations[index]):
        return None
    return index


class WeeklyInput:
    """Stateless dispatch for the two weekly-upgrade actions."""

    __slots__ = ()

    def apply_action(
        self, host: Any, action: dict[str, Any], action_type: str
    ) -> bool | None:
        if action_type == "choose_offer":
            offer = chosen_offer(host, action)
            if offer is None:
                return False
            host.resolve_week_boundary(offer)
            return True
        if action_type == "place_interchange":
            index = placement_station_index(host, action)
            if index is None:
                return False
            interchange.place(host, index)
            return True
        return None
