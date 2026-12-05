"""Whether the station-service oracle may skip snapshotting its pre-boarding steps.

``passenger_capacity.pure_service_action`` runs the unload, transfer, and
can-board steps of ``next_service_action`` saving only riders' ``next_station``
fields when ``saved_rider_stations`` shows those steps can run only shipped
code. The shipped boarding search then saves only the seeded RNG;
otherwise the whole query is snapshotted.
"""

from __future__ import annotations

import sys
from operator import is_
from types import FunctionType
from typing import Any

import accel

_MISSING = object()

# Everything a shipped game runs in the oracle before its boarding search, as
# (module, qualified name). Running exactly these on the shipped entity classes
# (whose data attributes are plain), that phase writes only the
# ``next_station`` field of the plans of riders aboard (``get_next_station``).
_PRE_BOARDING_CODE = (
    ("passenger_capacity", "next_service_action"),
    ("mediator", "Mediator.get_unloading_candidates_for_metro"),
    ("mediator", "Mediator.can_board_at_station"),
    ("passenger_flow", "PassengerFlow.get_unloading_candidates_for_metro"),
    ("passenger_flow", "PassengerFlow.can_board_at_station"),
    ("travel_plan", "TravelPlan.get_next_station"),
    ("entity.passenger", "Passenger.__hash__"),
    ("entity.holder", "Holder.has_room"),
    ("entity.metro", "Metro.capacity"),
    ("entity.carriage", "Carriage.capacity"),
    ("entity.station", "Station.has_room"),
    ("entity.station", "Station.__eq__"),
)
_ENTITY_CLASSES = (
    ("travel_plan", "TravelPlan"),
    ("entity.passenger", "Passenger"),
    ("entity.metro", "Metro"),
    ("entity.carriage", "Carriage"),
    ("entity.station", "Station"),
)
_shipped_callees: list[tuple[Any, ...]] = []
_NO_FIELDS: dict[str, Any] = {}


def _pre_boarding_callees(
    host: Any, service_action: Any, classes: tuple[Any, ...]
) -> tuple[Any, ...]:
    plan, passenger, metro, carriage, station = classes
    host_type = type(host)
    flow_type = type(getattr(host, "_passenger_flow", None))
    return (
        service_action,
        getattr(host_type, "get_unloading_candidates_for_metro", None),
        getattr(host_type, "can_board_at_station", None),
        getattr(flow_type, "get_unloading_candidates_for_metro", None),
        getattr(flow_type, "can_board_at_station", None),
        getattr(plan, "get_next_station", None),
        getattr(passenger, "__hash__", None),
        getattr(metro, "has_room", None),
        getattr(getattr(metro, "capacity", None), "fget", None),
        getattr(getattr(carriage, "capacity", None), "fget", None),
        getattr(station, "has_room", None),
        getattr(station, "__eq__", None),
    )


def _is_shipped(function: Any, module: str, qualname: str) -> bool:
    """Whether ``function`` is the one defined as ``qualname`` in ``module``'s file.

    Read from the code object, which a replacement copying the original's
    names (``functools.wraps``) does not share.
    """

    if qualname.endswith(".__hash__") and accel.is_plain_id_hash(function):
        # The shipped classes install the compiled ``hash(self.id)``.
        return True
    code = getattr(function, "__code__", None)
    return (
        type(function) is FunctionType
        and not hasattr(function, "__wrapped__")
        and code is not None
        and code.co_qualname == qualname
        and code.co_filename == getattr(sys.modules.get(module), "__file__", None)
    )


def saved_rider_stations(
    host: Any, metro: Any, station: Any, service_action: Any
) -> list[Any] | None:
    """Each rider plan's ``next_station`` field, before the pre-boarding phase.

    ``service_action`` is ``passenger_capacity.next_service_action`` as the
    oracle currently resolves it.

    ``None`` when that phase might run anything but the shipped code in
    ``_PRE_BOARDING_CODE``: a replaced or overridden method, an entity or plan
    of another type, a plan whose node path is not a list (the full restore
    rejects it), or an unexpected container. The whole query is snapshotted
    then.
    """

    # Looked up, not imported: this module stays free of entity/pygame imports.
    classes = tuple(
        getattr(sys.modules.get(module), name, None) for module, name in _ENTITY_CLASSES
    )
    plan_type, passenger_type, metro_type, carriage_type, station_type = classes
    if type(metro) is not metro_type or type(station) is not station_type:
        return None
    callees = _pre_boarding_callees(host, service_action, classes)
    if not (_shipped_callees and all(map(is_, callees, _shipped_callees[0]))):
        if not all(
            _is_shipped(function, module, qualname)
            for function, (module, qualname) in zip(callees, _PRE_BOARDING_CODE)
        ):
            return None
        _shipped_callees[:] = [callees]
    overrides = getattr(host, "__dict__", _NO_FIELDS)
    if "get_unloading_candidates_for_metro" in overrides or (
        "can_board_at_station" in overrides
    ):
        return None
    overrides = getattr(getattr(host, "_passenger_flow", None), "__dict__", _NO_FIELDS)
    if "get_unloading_candidates_for_metro" in overrides or (
        "can_board_at_station" in overrides
    ):
        return None
    if "has_room" in metro.__dict__ or "has_room" in station.__dict__:
        return None
    plans = getattr(host, "travel_plans", None)
    riders = metro.passengers
    carriages = metro.carriages
    if (
        type(plans) is not dict
        or type(riders) is not list
        or type(carriages) is not list
    ):
        return None
    for carriage in carriages:
        if type(carriage) is not carriage_type:
            return None
    saved = []
    for passenger in riders:
        if type(passenger) is not passenger_type:
            return None
        plan = plans.get(passenger)
        if plan is None:
            continue
        if type(plan) is not plan_type:
            return None
        fields = plan.__dict__
        if "get_next_station" in fields or type(fields.get("node_path")) is not list:
            return None
        saved.append((fields, fields.get("next_station", _MISSING)))
    return saved


# The shipped boarding search, after the pre-boarding steps. With
# ``mutate_travel_plans`` false it shuffles a fresh station list (the seeded
# RNG) and memoizes routes on graph nodes, and the oracle stops at the first
# boarder so later riders are not searched. It does not write a stored plan,
# the plan mapping, or a passenger list. Node memos are not restored today.
_BOARDING_CODE = (
    ("mediator", "Mediator.get_boarding_candidates_for_metro"),
    ("passenger_flow", "PassengerFlow.get_boarding_candidates_for_metro"),
    ("route_planner", "RoutePlanner.iter_boarding_candidates"),
    ("mediator", "Mediator.get_travel_plan_starting_with_path"),
    ("route_planner", "RoutePlanner.get_travel_plan_starting_with_path"),
    ("mediator", "Mediator.get_stations_for_shape_type"),
    ("route_planner", "RoutePlanner.get_stations_for_shape_type"),
    ("mediator", "Mediator.find_shared_path"),
    ("route_planner", "RoutePlanner.find_shared_path"),
    ("mediator", "Mediator.skip_stations_on_same_path"),
    ("route_planner", "RoutePlanner.skip_stations_on_same_path"),
    ("mediator", "Mediator.get_path_by_id"),
    ("route_planner", "RoutePlanner.get_path_by_id"),
    ("graph.graph_algo", "bfs"),
    ("travel_plan", "TravelPlan.__init__"),
    ("travel_plan", "TravelPlan.get_next_station"),
)
_BOARDING_OVERRIDES = (
    "get_boarding_candidates_for_metro",
    "get_travel_plan_starting_with_path",
    "get_stations_for_shape_type",
    "find_shared_path",
    "skip_stations_on_same_path",
    "get_path_by_id",
)
_shipped_boarding: list[tuple[Any, ...]] = []


def _boarding_callees(host: Any) -> tuple[Any, ...] | None:
    mediator = sys.modules.get("mediator")
    flow_module = sys.modules.get("passenger_flow")
    router_module = sys.modules.get("route_planner")
    graph_module = sys.modules.get("graph.graph_algo")
    plan_module = sys.modules.get("travel_plan")
    if None in (mediator, flow_module, router_module, graph_module, plan_module):
        return None
    mediator_type = mediator.Mediator
    flow_type = flow_module.PassengerFlow
    router_type = router_module.RoutePlanner
    plan_type = plan_module.TravelPlan
    if (
        type(host) is not mediator_type
        or type(getattr(host, "_passenger_flow", None)) is not flow_type
        or type(getattr(host, "_router", None)) is not router_type
        or mediator.bfs is not graph_module.bfs
    ):
        return None
    return (
        mediator_type.get_boarding_candidates_for_metro,
        flow_type.get_boarding_candidates_for_metro,
        router_type.iter_boarding_candidates,
        mediator_type.get_travel_plan_starting_with_path,
        router_type.get_travel_plan_starting_with_path,
        mediator_type.get_stations_for_shape_type,
        router_type.get_stations_for_shape_type,
        mediator_type.find_shared_path,
        router_type.find_shared_path,
        mediator_type.skip_stations_on_same_path,
        router_type.skip_stations_on_same_path,
        mediator_type.get_path_by_id,
        router_type.get_path_by_id,
        graph_module.bfs,
        plan_type.__init__,
        plan_type.get_next_station,
    )


def boarding_search_is_shipped(host: Any) -> bool:
    """Whether the boarding search can run with only the seeded RNG saved.

    False when a method it calls was replaced, its code was swapped, or the
    host overrides one: the full query snapshot is required then.
    """

    callees = _boarding_callees(host)
    if callees is None:
        return False
    codes = tuple(getattr(function, "__code__", None) for function in callees)
    if not (
        _shipped_boarding
        and codes == _shipped_boarding[0]
        and all(map(is_, callees, _shipped_boarding[1]))
    ):
        if not all(
            _is_shipped(function, module, qualname)
            for function, (module, qualname) in zip(callees, _BOARDING_CODE)
        ):
            return False
        _shipped_boarding[:] = [codes, callees]
    overrides = getattr(host, "__dict__", _NO_FIELDS)
    if any(name in overrides for name in _BOARDING_OVERRIDES):
        return False
    flow_overrides = getattr(host._passenger_flow, "__dict__", _NO_FIELDS)
    if "get_boarding_candidates_for_metro" in flow_overrides:
        return False
    return type(getattr(host, "travel_plans", None)) is dict


def restore_rider_stations(saved: list[Any]) -> None:
    for fields, value in saved:
        if value is _MISSING:
            fields.pop("next_station", None)
        elif fields.get("next_station", _MISSING) is not value:
            fields["next_station"] = value
