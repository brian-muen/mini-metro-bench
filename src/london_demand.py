"""London's daily demand schedules.

Normal-mode schedules, nominal hours and tension are modelled. Audio
synchronization, planner stall boosts and live city-centre motion are not.
"""

from __future__ import annotations

import math
from typing import Any

from geometry.type import ShapeType as S

WEEKDAY, WEEKEND, EVERY_DAY = 0x1F, 0x60, 0x7F
# (hour, day mask, destination, expected passengers before scale).
SCHEDULES = {
    S.CIRCLE: (
        (7, WEEKDAY, S.RECT, 1),
        (16, EVERY_DAY, S.TRIANGLE, 1),
        (11, WEEKEND, S.TRIANGLE, 0.75),
        (10, EVERY_DAY, S.CROSS, 0.25),
        (14, WEEKEND, S.WEDGE, 0.5),
        (9, WEEKEND, S.STAR, 0.25),
        (11, WEEKEND, S.DIAMOND, 0.25),
    ),
    S.TRIANGLE: (
        (18, EVERY_DAY, S.CIRCLE, 1),
        (15, WEEKEND, S.CIRCLE, 0.75),
        (15, WEEKEND, S.STAR, 0.25),
        (9, WEEKEND, S.PENTAGON, 0.25),
    ),
    S.RECT: (
        (17, WEEKDAY, S.CIRCLE, 1),
        (12, WEEKDAY, S.TRIANGLE, 0.5),
        (10, WEEKDAY, S.DIAMOND, 0.25),
        (13, WEEKDAY, S.PENTAGON, 0.25),
    ),
    S.PENTAGON: ((9, WEEKDAY, S.TRIANGLE, 0.25), (14, WEEKDAY, S.RECT, 0.25)),
    S.DIAMOND: ((10, WEEKDAY, S.RECT, 0.5),),
    S.STAR: ((12, WEEKDAY, S.TRIANGLE, 0.5), (15, WEEKEND, S.CIRCLE, 0.5)),
    S.CROSS: ((4, EVERY_DAY, S.CIRCLE, 0.25), (16, EVERY_DAY, S.CIRCLE, 0.25)),
    S.WEDGE: (
        (8, EVERY_DAY, S.CIRCLE, 0.25),
        (16, EVERY_DAY, S.CIRCLE, 0.25),
        (13, WEEKEND, S.CIRCLE, 0.5),
    ),
}
HOUR_MS = 20_000 / 24


def tension(day: int) -> float:
    weekday = day % 7
    return 1 + 0.08 * (0.2 * min(day // 7, 24) + (0.06 * weekday if weekday < 5 else 0))


def centrality(position: Any, center: tuple[float, float]) -> float:
    distance = math.hypot(position.left - center[0], position.top - center[1])
    return 1.1 - 0.6 * (min(27, max(9, math.sqrt(distance))) - 9) / 18


def daily_events(shape: S, *, day: int, scale: float, rng: Any) -> list[tuple[int, S]]:
    """Nominal hours (possibly >=24) and destination shapes for one origin/day."""
    if day < 7 and scale > 1:
        scale = 1 + (scale - 1) * math.sin(day / 7)
    events = []
    for hour, mask, destination, count in SCHEDULES[shape]:
        if not mask & (1 << (day % 7)):
            continue
        expected = count * scale * tension(day)
        whole = math.floor(expected)
        whole += rng.random() < expected - whole
        events.extend((hour + 2 * i, destination) for i in range(whole))
    return sorted(events, key=lambda event: event[0])


class LondonDemand:
    """Per-game pending demand, included in expert replay digests, never host-global."""

    def __init__(self) -> None:
        self.generated_days: dict[int, int] = {}
        self.pending: list[tuple[int, int, S]] = []
        # Day and station count already generated. Not part of the checkpoint:
        # a restored demand regenerates on the next tick.
        self._ready_day: int | None = None
        self._ready_count = -1

    def generate(self, host: Any) -> None:
        day = host.time_ms // 20_000
        count = len(host.stations)
        if day == self._ready_day and count == self._ready_count:
            return
        rng = host.context.python_random
        center = None
        for index, station in enumerate(host.stations):
            previous = self.generated_days.get(index, -1)
            if previous == day:
                continue
            if center is None:
                center = (
                    sum(s.position.left for s in host.stations) / count,
                    sum(s.position.top for s in host.stations) / count,
                )
            # New stations begin at activation; never backfill days before they opened.
            first = day if previous < 0 else previous + 1
            for scheduled_day in range(first, day + 1):
                scale = centrality(station.position, center)
                for hour, destination in daily_events(
                    station.shape.type, day=scheduled_day, scale=scale, rng=rng
                ):
                    due = round((scheduled_day * 24 + hour) * HOUR_MS)
                    if previous >= 0 or due >= host.time_ms:
                        self.pending.append((due, index, destination))
            self.generated_days[index] = day
        self._ready_day = day
        self._ready_count = count

    def advance(
        self,
        host: Any,
        passenger_factory: Any,
        shape_factory: Any,
        color: Any,
        size: int,
    ) -> None:
        self.generate(host)
        self.pending.sort(key=lambda event: (event[0], event[1]))
        available = set(host.get_station_shape_types())
        # Pending is sorted by due time, so the first future event ends the scan
        # and everything before it is due (spawned or dropped), same as rebuilding
        # the list from the events still in the future.
        keep_from = len(self.pending)
        for index, (due, station_index, destination) in enumerate(self.pending):
            if due > host.time_ms:
                keep_from = index
                break
            station = host.stations[station_index]
            # Nominal single-event scheduling guard. This is deliberately not a
            # global hard capacity: transfers/alights have independent semantics.
            if destination not in available or len(station.passengers) >= 18:
                continue
            passenger = passenger_factory(shape_factory(destination, color, size))
            station.passengers.append(passenger)
            host.passengers.append(passenger)
        del self.pending[:keep_from]

    def checkpoint(self) -> dict:
        return {
            "generatedDays": sorted(self.generated_days.items()),
            "pending": [
                (due, index, shape.value) for due, index, shape in self.pending
            ],
        }
