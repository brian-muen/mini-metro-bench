"""Station overcrowding timer (``mm-current-7``).

``station.overcrowding_ms`` records elapsed time from 0 to 45000 + grace:

- A station is overcrowded with more waiting passengers than its capacity. The
  first overcrowded step creates the timer without counting.
- While overcrowded it counts up, except while any train is stopped at the station.
- Not overcrowded, it first drops any time spent in the grace,
  counts back at the same rate, and is deleted at zero. Rising out
  of the grace window restores the default 2 s grace.
- It expires at 45 s plus the grace (2 s): the ring is full at 45 s.
- The weekly upgrade choice gives every station with a timer at least 5 s more.
- Game over is checked once per in-game hour (20 s / 24); a station that recovered
  before the check has not expired. This approximation checks at the boundary
  itself, without audio look-ahead; the appropriate look-ahead size is unknown.
"""

from __future__ import annotations

from typing import Any, Callable

LIMIT_MS = 45000
GRACE_MS = 2000
WEEK_START_GRACE_MS = 5000
_DAY_MS = 20000


def timer_active(station: Any) -> bool:
    return getattr(station, "overcrowding_active", False)


def _grace(station: Any) -> int:
    return getattr(station, "overcrowding_grace_ms", GRACE_MS)


def expired(station: Any) -> bool:
    return timer_active(station) and station.overcrowding_ms >= LIMIT_MS + _grace(
        station
    )


def ring_fraction(host: Any, station: Any) -> float:
    return min(station.overcrowding_ms, LIMIT_MS) / LIMIT_MS


def _hour(time_ms: float) -> int:
    return int(time_ms * 24 // _DAY_MS)


def update(host: Any, dt_ms: int, *, threshold: Callable[[Any], int]) -> None:
    """Advance every station's timer by ``dt_ms``, then check game over on an
    hour boundary. ``host.game_over_suppressed`` holds a timer short of expiry."""

    suppressed = getattr(host, "game_over_suppressed", False)
    stopped = {
        id(metro.current_station)
        for metro in host.metros
        if getattr(metro, "current_station", None) is not None
    }
    for station in host.stations:
        if len(station.passengers) > threshold(station):
            if not timer_active(station):
                station.overcrowding_active = True
                station.overcrowding_grace_ms = GRACE_MS
                station.overcrowding_ms = 0
            elif id(station) not in stopped and not expired(station):
                station.overcrowding_ms = min(
                    station.overcrowding_ms + dt_ms, LIMIT_MS + _grace(station)
                )
        elif timer_active(station):
            station.overcrowding_ms = min(station.overcrowding_ms, LIMIT_MS) - dt_ms
            station.overcrowding_grace_ms = GRACE_MS
            if station.overcrowding_ms <= 0:
                station.overcrowding_ms = 0
                station.overcrowding_active = False
        if suppressed and expired(station):
            station.overcrowding_ms = LIMIT_MS + _grace(station) - 1
    hour = _hour(host.time_ms)
    previous = getattr(host, "overcrowding_checked_hour", None)
    host.overcrowding_checked_hour = hour
    if previous is None or hour == previous or suppressed:
        return
    for station in host.stations:
        if expired(station):
            host.overcrowded_station = station
            host.is_game_over = True
            return


def start_week(host: Any) -> None:
    """Give each station with a timer at least 5 s more at the start of a week."""

    for station in host.stations:
        if timer_active(station):
            remaining = LIMIT_MS - station.overcrowding_ms
            station.overcrowding_grace_ms = max(
                _grace(station), WEEK_START_GRACE_MS - remaining
            )
