"""Explain why ``choose_offer`` / ``place_interchange`` was rejected.

Split out of ``action_rejection`` (size budget). Same contract: called only right after a
rejection, re-checks the weekly_input preconditions in the same order against the unchanged
state, and says what was wrong, which input caused it, and what would be accepted.
"""

from __future__ import annotations

from typing import Any

import interchange
from config import WEEK_LENGTH_STEPS


def _offer_menu(host: Any) -> str:
    return ", ".join(
        f"{index}={offer.label}" for index, offer in enumerate(host.current_offers)
    )


def explain_choose_offer(host: Any, action: dict) -> str:
    if getattr(host, "week_calendar", False) is not True:
        return (
            "choose_offer needs the weekly calendar, which is off in this game; "
            "create the env with MiniMetroEnv(weekly_offers=True) to get weekly offers"
        )
    if not host.is_week_boundary_pending:
        week = getattr(host, "week_length_steps", WEEK_LENGTH_STEPS)
        next_boundary = (host.week_index + 1) * week
        return (
            "no weekly offer is pending: offers appear when a week ends and the game "
            f"holds; the next boundary is at step {next_boundary} (now step "
            f"{host.steps}). Check observation['structured']['weekly']['pending'] "
            "before choosing"
        )
    index = action.get("offer_index")
    count = len(host.current_offers)
    if "offer_index" not in action:
        return f"choose_offer needs 'offer_index' (pending offers: {_offer_menu(host)})"
    if type(index) is not int:
        return (
            f"'offer_index' must be an int, got {index!r} "
            f"(pending offers: {_offer_menu(host)})"
        )
    if not 0 <= index < count:
        return (
            f"offer_index {index} does not exist; pick 0..{count - 1} "
            f"(pending offers: {_offer_menu(host)})"
        )
    return (
        f"choose_offer {index} was rejected by an internal consistency check that no "
        "input change can fix directly; retry after a short wait"
    )


def explain_place_interchange(host: Any, action: dict) -> str:
    inventory = getattr(host, "interchange_inventory", 0)
    if type(inventory) is not int or inventory <= 0:
        return (
            "no Interchange in inventory (0): win one by choosing an Interchange "
            "weekly offer with choose_offer first"
        )
    if "station_index" not in action:
        return (
            f"place_interchange needs 'station_index' ({inventory} Interchange in "
            f"inventory; eligible stations: {_eligible(host)})"
        )
    index = action["station_index"]
    if type(index) is not int or not 0 <= index < len(host.stations):
        return (
            f"station index {index!r} does not exist; stations are "
            f"S0..S{len(host.stations) - 1} (eligible: {_eligible(host)})"
        )
    if interchange.is_interchange(host.stations[index]):
        return (
            f"S{index} is already an Interchange; pick a station without one "
            f"(eligible: {_eligible(host)})"
        )
    return (
        f"place_interchange on S{index} was rejected by an internal consistency check "
        "that no input change can fix directly; retry after a short wait"
    )


def _eligible(host: Any) -> str:
    indices = interchange.eligible_station_indices(host)
    return ", ".join(f"S{i}" for i in indices) if indices else "none"
