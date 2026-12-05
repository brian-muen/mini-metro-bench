"""One London simulation tick that coasts, dwells, and ages.

The tick mutates the existing entities and returns True, or returns None
before any write so ``PassengerFlow.increment_time`` runs unchanged. A train
that must brake or arrive uses the Python move for that train only. A boarding
that would finish, a spawn, a planless rider, a snap blip, and a day that
still needs generating stay in the Python tick.
"""

from __future__ import annotations


def _due_key(event):
    return (event[0], event[1])


def _python_metro(host, path, metro, scaled, nodes):
    """The Python move for one train this tick cannot coast or keep dwelling."""

    if metro.current_station is not None and not (metro.stop_time_remaining_ms > 0):
        host.start_station_stop_if_needed(metro, metro.current_station, nodes)
    path.move_metro(
        metro,
        scaled,
        should_stop_at_next_station=lambda metro=metro, nodes=nodes: (
            host.should_stop_at_next_station(metro, nodes)
        ),
    )
    if metro.just_arrived_and_stopped and metro.current_station is not None:
        host.start_station_stop_if_needed(metro, metro.current_station, nodes)


_lane = None
_BENT_LANES = None
_service_rate = None
_Mediator = None
_cached_service_action = None
_interchange = None


def _modules():
    """The modules a quiet tick calls, loaded once so a tick does not import."""

    global _lane, _BENT_LANES, _service_rate, _Mediator, _cached_service_action
    global _interchange
    if _lane is None:
        import accel.lane as lane
        import interchange

        from entity.path import _BENT_LANES as bent_lanes
        from mediator import Mediator
        from service_reuse import cached_service_action

        _lane = lane
        _BENT_LANES = bent_lanes
        _service_rate = interchange.service_rate
        _Mediator = Mediator
        _cached_service_action = cached_service_action
        _interchange = interchange
    return _lane, _BENT_LANES, _service_rate, _Mediator, _cached_service_action


def age_waiting(host, dt_ms):
    """Age waiting passengers, or None so ``update_waiting_and_game_over`` runs.

    Same writes as ``game_over_update``. A non-int timer or an unknown rule
    declines before any write.
    """

    if host.is_game_over:
        return True
    limit = host.passenger_max_wait_time_ms
    rule = host.game_over_rule
    if type(dt_ms) is not int or type(limit) is not int or type(rule) is not str:
        return None
    stations = host.stations
    for station in stations:
        if type(station.overcrowding_ms) is not int:
            return None
        for passenger in station.passengers:
            if type(passenger.wait_ms) is not int:
                return None
    suppressed = getattr(host, "game_over_suppressed", False)
    if rule == "overdue_passengers":
        threshold = host.overdue_passenger_threshold
        if type(threshold) is not int:
            return None
        ix = None
        normal = None
        cap = None
    elif rule == "overcrowding":
        cap = host.station_overcrowding_limit_ms
        normal = host.station_overcrowding_threshold
        ix = _interchange.interchange_overcrowding_threshold
        if type(cap) is not int or type(normal) is not int or type(ix) is not int:
            return None
        threshold = None
    else:
        return None

    over = 0
    for station in stations:
        for passenger in station.passengers:
            passenger.wait_ms += dt_ms
            if passenger.wait_ms >= limit:
                over += 1
    if rule == "overdue_passengers":
        if over >= threshold and not suppressed:
            host.is_game_over = True
        return True
    for station in stations:
        mark = ix if getattr(station, "is_interchange", False) is True else normal
        if len(station.passengers) > mark:
            station.overcrowding_ms += dt_ms
        else:
            nxt = station.overcrowding_ms - dt_ms
            station.overcrowding_ms = nxt if nxt > 0 else 0
    for station in stations:
        if station.overcrowding_ms >= cap:
            if suppressed:
                station.overcrowding_ms = cap - 1
                continue
            host.overcrowded_station = station
            host.is_game_over = True
            return True
    return True


def quiet_tick(host, dt_ms, get_graph_builder):
    """Apply one quiet tick, or None so the Python tick runs.

    Checked before any write. A coast that passed the check and then declines
    on the write is a bug in this split, and raises rather than leaving a
    half-updated train.
    """

    lane, bent_lanes, service_rate, Mediator, cached_service_action = _modules()

    speed = host.game_speed_multiplier
    if (
        type(dt_ms) is not int
        or type(speed) is not int
        or type(host.time_ms) is not int
        or speed < 0
    ):
        return None
    scaled = dt_ms * speed
    if scaled < 0:
        return None
    ruleset = getattr(host, "ruleset", None)
    if getattr(ruleset, "london_spawning", False) is not True:
        return None
    has_plan = getattr(type(host), "passenger_has_travel_plan", None)
    if (
        has_plan is not Mediator.passenger_has_travel_plan
        or has_plan.__code__ is not Mediator.passenger_has_travel_plan.__code__
    ):
        return None

    new_time = host.time_ms + scaled
    try:
        demand = host.london_demand
        if (
            new_time // 20_000 != demand._ready_day
            or len(host.stations) != demand._ready_count
        ):
            return None
        for event in demand.pending:
            if event[0] <= new_time:
                return None
    except (AttributeError, TypeError):
        return None

    intervals = host.station_spawn_interval_steps
    since = host.station_steps_since_last_spawn
    plans = host.travel_plans
    for station in host.stations:
        if station not in intervals or station not in since or station.snap_blips:
            return None
        for passenger in station.passengers:
            plan = plans.get(passenger) if passenger in plans else None
            if plan is None or plan.next_path is None:
                return None

    # One entry per metro, in move order. "brake" will not arrive this tick, so
    # the passenger step can stay inlined. "python" might arrive or open a stop,
    # and then the passenger step runs.
    script = []
    needs_python = False
    has_brake = False
    for path in host.paths:
        for metro in path.metros:
            if metro.current_station is not None:
                remaining = metro.stop_time_remaining_ms
                if type(remaining) is not int or remaining <= 0:
                    script.append(("python", path, metro))
                    needs_python = True
                    continue
                script.append(("dwell", metro))
                continue
            segment = metro.current_segment
            polyline = None if segment is None else segment.polyline
            found = None if polyline is None else bent_lanes.get(id(polyline))
            if (
                segment is not None
                and segment.is_bent
                and found is not None
                and found[0] is polyline
            ):
                coasted = lane.coast_prepared(
                    metro, scaled, polyline, found[1], found[2], False, dry=True
                )
                if type(coasted) is tuple and len(coasted) == 3:
                    script.append(("coast", metro, coasted))
                    continue
                if coasted == ("brake",):
                    script.append(("brake", path, metro))
                    has_brake = True
                    continue
            script.append(("python", path, metro))
            needs_python = True

    # An arrival or a stop that is opening keeps the passenger step in Python.
    # A brake does not: the train cannot reach a station this tick, so a
    # mid-boarding dwell still advances here. A boarding that would finish, or
    # a service action the cache cannot reuse, keeps the passenger step too.
    progress = []
    nodes = None
    needs_passengers = needs_python
    at_station = any(metro.current_station is not None for metro in host.metros)
    if needs_python or has_brake or at_station:
        nodes = get_graph_builder()(host.stations, host.paths)
    if not needs_passengers and at_station:
        for metro in host.metros:
            station = metro.current_station
            if station is None:
                continue
            hit, action, _key = cached_service_action(host, metro, station, nodes)
            if not hit or action is None:
                return None
            interval = metro.boarding_time_per_passenger_ms
            done = metro.boarding_progress_ms
            rate = service_rate(station)
            if (
                type(interval) is not int
                or interval <= 0
                or type(done) is not int
                or not 0 <= done < interval
                or type(rate) is not int
                or rate <= 0
            ):
                return None
            needed = -(-(interval - done) // rate)
            consumed = scaled if scaled < needed else needed
            updated = done + consumed * rate
            if updated > interval:
                updated = interval
            if updated >= interval:
                needs_passengers = True
                progress = []
                break
            progress.append((metro, updated, interval - updated))

    host.time_ms = new_time
    host.steps = host.time_ms * 60 // 1000
    for station in host.stations:
        station.snap_blips = []
    for item in script:
        kind = item[0]
        if kind == "coast":
            lane.commit_coast(item[1], item[2])
        elif kind == "dwell":
            item[1].just_arrived_and_stopped = False
        else:
            _python_metro(host, item[1], item[2], scaled, nodes)
    demand.pending.sort(key=_due_key)
    if needs_passengers:
        host.move_passengers(scaled)
    else:
        for metro, updated, stop in progress:
            metro.boarding_progress_ms = updated
            metro.stop_time_remaining_ms = stop
            metro.speed = 0
    was_over = host.is_game_over
    if age_waiting(host, scaled):
        if not was_over and host.is_game_over:
            host._input.clear_transient_input(host)
    else:
        host.update_waiting_and_game_over(scaled)
    return True
