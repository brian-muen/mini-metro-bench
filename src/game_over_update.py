"""Waiting-time aging and the game-over rules, applied once per simulation step."""

from __future__ import annotations

from typing import Any

import overcrowding_original
from interchange import overcrowding_threshold


def update_waiting_and_game_over(host: Any, dt_ms: int) -> None:
    """Age every waiting passenger, then apply the host's game-over rule.

    ``host.game_over_suppressed`` (the coached tutorial's sandbox switch) keeps the
    rule measuring without ever flipping ``is_game_over``: the legacy rule simply
    does not trigger, and an overcrowding timer is held one millisecond short of
    its limit so the ring fills to scale and drains as soon as the station is
    relieved.
    """

    if host.is_game_over:
        return

    waiting_over_limit = 0
    for station in host.stations:
        for passenger in station.passengers:
            passenger.wait_ms += dt_ms
            if passenger.wait_ms >= host.passenger_max_wait_time_ms:
                waiting_over_limit += 1

    suppressed = getattr(host, "game_over_suppressed", False)
    if host.game_over_rule == "overdue_passengers":
        if waiting_over_limit >= host.overdue_passenger_threshold and not suppressed:
            host.is_game_over = True
        return

    if getattr(getattr(host, "ruleset", None), "original_overcrowding", False):
        overcrowding_original.update(
            host, dt_ms, threshold=lambda station: overcrowding_threshold(host, station)
        )
        return
    for station in host.stations:
        if len(station.passengers) > overcrowding_threshold(host, station):
            station.overcrowding_ms += dt_ms
        else:
            station.overcrowding_ms = max(0, station.overcrowding_ms - dt_ms)
    for station in host.stations:
        if station.overcrowding_ms >= host.station_overcrowding_limit_ms:
            if suppressed:
                station.overcrowding_ms = host.station_overcrowding_limit_ms - 1
                continue
            host.overcrowded_station = station
            host.is_game_over = True
            return
