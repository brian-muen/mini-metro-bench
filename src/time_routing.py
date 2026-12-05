"""Passengers route by estimated time and board a specific train (``mm-current-12``).

Each passenger's search uses connections that are each one train's next hop in its
current direction, costed from the train's timetable:

- riding on with the same train costs that train's time to the next station;
- boarding a train costs waiting for its estimated arrival, plus one whole lap of it when
  it is full or arrives too soon to catch (0.2 s of slack per stop it still makes, at
  most 10), plus the ride; changing to another train adds 5 s;
- the goal is any station of the passenger's shape; the least time wins and a tie goes to
  the fewer hops.

A waiting passenger boards a train only if its best route starts with that train to the
train's next station, and a rider gets off where its best route stops continuing on the
train. Both are searched afresh
each time, so no one is committed to a line.

A train's timetable runs one lap ahead: the kinematic time to its next station (current
speed, accelerating to top speed), then each hop's length at top speed, with
3.5 s at each stop between. This fixed dwell is an approximation; it does not depend
on who boards at each station.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

from line_geometry import polyline_length

ROUTE_CHANGE_COST = 5.0
STATION_LOADING_COST = 3.5
SLACK_PER_STOP = 0.2
SLACK_STOPS = 10


def enabled(host: Any) -> bool:
    return getattr(getattr(host, "ruleset", None), "time_routing", False)


class _Connection:
    __slots__ = ("train", "start", "end", "depart", "arrive", "stops", "index")

    def __init__(self, train, start, end, depart, arrive, stops, index):
        self.train, self.start, self.end = train, start, end
        self.depart, self.arrive, self.stops, self.index = depart, arrive, stops, index


def _hop_lengths(path: Any) -> list[float]:
    return [
        polyline_length([p.to_tuple() for p in segment.polyline])
        for segment in path.path_segments
    ]


def _route(path: Any, metro: Any) -> tuple[list[int], float] | None:
    """The station indices a train visits over one lap, from the next one it reaches,
    and the distance (px) still to run to that first station."""

    stations = path.stations
    count = len(stations)
    if count < 2 or metro.current_segment is None:
        return None
    looped = path.is_looped and count >= 3
    try:
        index = path.segments.index(metro.current_segment)
    except ValueError:
        return None
    forward = metro.is_forward
    if metro.current_station is not None:
        here = next(
            (i for i, s in enumerate(stations) if s is metro.current_station), None
        )
        if here is None:
            return None
        first, remaining = here, 0.0
    elif index % 2 == 0:
        hop = index // 2
        segment = metro.current_segment
        progress = segment.progress_of(metro.position)
        length = polyline_length([p.to_tuple() for p in segment.polyline])
        first = (hop + 1) % count if forward else hop
        remaining = (1 - progress) * length if forward else progress * length
    else:  # padding at a station: the train is all but there
        hop = index // 2
        first = (hop + 1) % count if forward else hop + 1
        first %= count
        remaining = 0.0
    order = [first]
    position, heading = first, forward
    steps = count if looped else 2 * (count - 1)
    for _ in range(steps):
        if looped:
            position = (position + (1 if heading else -1)) % count
        else:
            if heading and position == count - 1:
                heading = False
            elif not heading and position == 0:
                heading = True
            position += 1 if heading else -1
        order.append(position)
    return order, remaining


def _first_leg_seconds(metro: Any, distance: float) -> float:
    """Seconds to run ``distance`` px from the current speed, accelerating to the top."""

    if distance <= 0:
        return 0.0
    v, top = metro.speed, metro.max_speed
    a = metro.acceleration_per_ms
    if top <= 0:
        return math.inf
    if a <= 0 or v >= top:
        return distance / max(v, 1e-12) / 1000
    ramp = (top * top - v * v) / (2 * a)
    if distance <= ramp:
        ms = (math.sqrt(v * v + 2 * a * distance) - v) / a
    else:
        ms = (top - v) / a + (distance - ramp) / top
    return ms / 1000


class Timetable:
    """Every train's connections for one tick."""

    def __init__(self, host: Any):
        self.by_station: dict[int, list[_Connection]] = {}
        self.lap: dict[int, tuple[float, int]] = {}
        self.chain: dict[int, list[_Connection]] = {}
        for path in host.paths:
            if getattr(path, "is_being_created", False):
                continue
            lengths = _hop_lengths(path)
            looped = path.is_looped and len(path.stations) >= 3
            for metro in path.metros:
                if getattr(metro, "relocation", None) is not None:
                    continue  # picked up: it carries no one onward
                if metro.is_unassignment_queued:
                    continue
                route = _route(path, metro)
                if route is None:
                    continue
                order, remaining = route
                t = _first_leg_seconds(metro, remaining)
                top = metro.max_speed * 1000  # px per second
                chain = []
                for k in range(len(order) - 1):
                    a, b = order[k], order[k + 1]
                    hop = _hop_index(a, b, len(path.stations), looped)
                    ride = lengths[hop] / top if top > 0 else math.inf
                    depart = t
                    arrive = t + ride
                    connection = _Connection(
                        metro, path.stations[a], path.stations[b], depart, arrive, k, k
                    )
                    chain.append(connection)
                    self.by_station.setdefault(id(connection.start), []).append(
                        connection
                    )
                    t = arrive + STATION_LOADING_COST
                self.chain[id(metro)] = chain
                # One lap is from the first departure to the same one a lap later.
                start = chain[0].depart if chain else 0.0
                self.lap[id(metro)] = (t - start, len(chain))


def _hop_index(a: int, b: int, count: int, looped: bool) -> int:
    if looped and {a, b} == {0, count - 1} and count >= 3:
        return count - 1
    return min(a, b)


def _free_seats(train: Any, station: Any) -> int:
    free = train.capacity - len(train.passengers)
    shape = station.shape.type
    leaving = sum(1 for p in train.passengers if p.destination_shape.type == shape)
    return free + leaving


def first_leg(
    table: Timetable, passenger: Any, station: Any, riding: Any = None
) -> tuple[Any, Any] | None:
    """(train, next station) that ``passenger`` at ``station`` should take next, or None.

    ``riding`` is the train the passenger is on, which it may stay on for free.
    """

    found = _search(table, passenger, station, riding)
    return found[0] if found is not None else None


def _search(
    table: Timetable, passenger: Any, station: Any, riding: Any = None
) -> tuple[tuple[Any, Any], Any] | None:
    """The fastest route's first leg and the station where it leaves that first train."""

    shape = passenger.destination_shape.type
    counter = 0
    # (time, hops, tiebreak, station, arrived-by connection, first leg, where the
    # first train is left so far, still on the first train)
    frontier = [(0.0, 0, counter, station, None, None, None, True)]
    best: dict[tuple[int, int], float] = {}
    while frontier:
        time, hops, _, here, came, first, alight, aboard = heapq.heappop(frontier)
        if hops > 0 and here.shape.type == shape:
            return first, alight
        state = (id(here), id(came) if came is not None else 0)
        if best.get(state, math.inf) <= time:
            continue
        best[state] = time
        on = came.train if came is not None else riding
        for connection in table.by_station.get(id(here), ()):
            stays = on is connection.train and _continues(
                table, came, connection, riding
            )
            if stays:
                # Staying on: the train's own times, stops on the way included.
                since = came.arrive if came is not None else connection.depart
                cost = time + (connection.arrive - since)
            else:
                cost = _board(table, connection, time, station, passenger)
                if cost is None:
                    continue
                if on is not None:
                    cost += ROUTE_CHANGE_COST
            counter += 1
            leg = first if first is not None else (connection.train, connection.end)
            on_first = first is None or (aboard and stays)
            heapq.heappush(
                frontier,
                (
                    cost,
                    hops + 1,
                    counter,
                    connection.end,
                    connection,
                    leg,
                    connection.end if on_first else alight,
                    on_first,
                ),
            )
    return None


def _continues(table: Timetable, came: Any, connection: Any, riding: Any) -> bool:
    if came is None:
        # A rider at its current station stays on for the train's next hop only.
        chain = table.chain.get(id(riding), ())
        return bool(chain) and chain[0] is connection
    chain = table.chain.get(id(came.train), ())
    nxt = came.index + 1
    return nxt < len(chain) and chain[nxt] is connection


def _board(
    table: Timetable, connection: Any, time: float, origin: Any, passenger: Any
) -> float | None:
    """Arrival time at ``connection.end`` boarding its train, waiting as needed."""

    train = connection.train
    lap, lap_stops = table.lap.get(id(train), (math.inf, 0))
    depart, stops = connection.depart, connection.stops
    if train.passengers and passenger in train.passengers:
        full = False
    else:
        full = _free_seats(train, connection.start) < 1
    if full:
        depart, stops = depart + lap, stops + lap_stops
    while depart < time + SLACK_PER_STOP * min(stops, SLACK_STOPS):
        if not math.isfinite(lap) or lap <= 0:
            return None
        depart, stops = depart + lap, stops + lap_stops
    return depart + (connection.arrive - connection.depart)


def timetable(host: Any) -> Timetable:
    """This tick's timetable, built once per tick."""

    stamp = (
        host.time_ms,
        getattr(host, "steps", None),
        tuple(
            (id(p), len(p.stations), p.is_looped, tuple(id(m) for m in p.metros))
            for p in host.paths
        ),
        # Trains move within a tick before stations are served.
        tuple(
            (
                id(m),
                id(m.current_segment),
                id(m.current_station),
                m.position.left,
                m.position.top,
                m.is_forward,
                getattr(m, "relocation", None) is not None,
                m.is_unassignment_queued,
            )
            for p in host.paths
            for m in p.metros
        ),
    )
    cached = getattr(host, "_timetable", None)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    table = Timetable(host)
    host._timetable = (stamp, table)
    return table


def next_station_of(table: Timetable, metro: Any) -> Any | None:
    """The station after the one a train is at (or reaches next)."""

    chain = table.chain.get(id(metro), ())
    return chain[0].end if chain else None


def _onward(host: Any, metro: Any, station: Any) -> tuple[Any, Any]:
    """This tick's timetable and the station ``metro`` goes on to from ``station``."""

    table = timetable(host)
    chain = table.chain.get(id(metro), ())
    if not chain or chain[0].start is not station:
        return table, None
    return table, chain[0].end


def boarders(host: Any, metro: Any, station: Any, first_only: bool) -> list:
    """Waiting passengers whose fastest route starts with this train."""

    table, onward = _onward(host, metro, station)
    if onward is None:
        return []
    boarders = []
    for passenger in station.passengers:
        if first_leg(table, passenger, station) == (metro, onward):
            boarders.append(passenger)
            if first_only:
                break
    return boarders


def ride_plan(host: Any, metro: Any, station: Any, passenger: Any, nodes: dict) -> None:
    """Store a boarder's plan: ride this train's line to where its
    fastest route leaves the train. Reroutes, line removal and saves read the plan, so
    it must name the line the passenger actually rides."""

    found = _search(timetable(host), passenger, station)
    path = host.get_path_by_id(metro.path_id)
    if found is None or found[0][0] is not metro or path is None:
        return
    alight = found[1]
    node = next((node for key, node in nodes.items() if key is alight), None)
    if node is None:
        return
    from travel_plan import TravelPlan  # here: keeps passenger_flow's imports light

    plan = TravelPlan([node])
    plan.next_path = path
    plan.next_station = alight
    host.travel_plans[passenger] = plan


def leaves(host: Any, metro: Any, station: Any, passenger: Any) -> bool:
    """Whether a rider's fastest route stops continuing on this train here."""

    table, onward = _onward(host, metro, station)
    if onward is None:
        return False
    leg = first_leg(table, passenger, station, riding=metro)
    return leg is not None and leg != (metro, onward)
