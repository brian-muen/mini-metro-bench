"""Observation blocks ``MiniMetroEnv.observe`` adds only when their feature is active.

Every helper returns an empty mapping (or nothing) when the feature is off, so the
default environment's observation stays byte-identical to what it always was. The weekly
blocks moved here from ``env.py`` unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from config import (
    interchange_boarding_speed_multiplier,
    interchange_overcrowding_threshold,
)
from interchange import is_interchange, overcrowding_threshold
from offers import OfferKind

# The integer code of an offer kind in the ``weekly_offer_kinds`` array.
OFFER_KIND_CODES: Dict[str, int] = {kind.value: i for i, kind in enumerate(OfferKind)}


def station_weekly_fields(mediator: Any, station: Any, weekly_offers: bool) -> Dict:
    if not weekly_offers:
        return {}
    return {
        "is_interchange": is_interchange(station),
        "overcrowding_threshold": overcrowding_threshold(mediator, station),
        "capacity": None
        if getattr(station, "unbounded_waiting", False)
        else station.capacity,
        **(
            {"arrival_queue_limit": 18}
            if getattr(station, "unbounded_waiting", False)
            else {}
        ),
    }


def line_credits_block(mediator: Any) -> Dict[str, Any]:
    """Top-level ``line_credits``; absent under a ruleset with no currency, where the
    credits do not exist (``score`` is then the deliveries)."""

    if not mediator.ruleset.currency:
        return {}
    return {"line_credits": mediator.line_credits}


def line_limits_block(mediator: Any, preset_active: bool) -> Dict[str, Any]:
    """Top-level ``line_limits`` under a rules preset: unlocked line slots, the most
    that can ever unlock, and the per-line locomotive cap (None when uncapped), which
    a policy needs to tell whether a new line or another train is possible."""

    if not preset_active:
        return {}
    return {
        "line_limits": {
            "unlocked": mediator.unlocked_num_paths,
            "max": mediator.num_paths,
            "locomotives_per_line": mediator.ruleset.max_locomotives_per_line,
        }
    }


def weekly_block(mediator: Any, weekly_offers: bool) -> Dict[str, Any]:
    """The ``weekly`` observation block (absent unless ``weekly_offers``)."""

    if not weekly_offers:
        return {}
    interchanges = [
        index
        for index, station in enumerate(mediator.stations)
        if is_interchange(station)
    ]
    return {
        "weekly": {
            "week_index": mediator.week_index,
            "pending": mediator.is_week_boundary_pending,
            "offers": [
                {"index": index, "kind": offer.kind.value, "label": offer.label}
                for index, offer in enumerate(mediator.current_offers)
            ],
            "interchange": {
                "inventory": mediator.interchange_inventory,
                "placed_station_indices": interchanges,
                "placed_station_ids": [
                    mediator.stations[index].id for index in interchanges
                ],
                "overcrowding_threshold": interchange_overcrowding_threshold,
                "boarding_speed_multiplier": interchange_boarding_speed_multiplier,
            },
        }
    }


def geometry_block(mediator: Any) -> Dict[str, Any]:
    """Top-level ``line_geometry``; absent on the default straight lines."""

    geometry = getattr(mediator, "line_geometry", "straight")
    block = {} if geometry == "straight" else {"line_geometry": geometry}
    if getattr(getattr(mediator, "map_definition", None), "world_layout", False):
        from london_world import observation

        block.update(observation(mediator))
    return block


def path_geometry_fields(mediator: Any, path: Any) -> Dict[str, Any]:
    """A path's ``segment_polylines``: the polyline the game drives each hop along.

    One list of ``(x, y)`` points per hop (station i to i+1, plus the closing hop of a
    loop), bend points included. Absent on straight lines, where each hop is the chord
    between its two stations.
    """

    if getattr(mediator, "line_geometry", "straight") == "straight":
        return {}
    return {
        "segment_polylines": [
            [point.to_tuple() for point in segment.polyline]
            for segment in path.path_segments
        ]
    }


def overcrowding_ms_array(stations: List[Any]) -> Any:
    """The int64 overcrowding timers, the first array ``extra_arrays`` builds.

    Of the observation's fixed-width values, only these grow with ``dt_ms``
    without bound (one huge tick on an overcrowded station), so this is the
    conversion a valid game can make fail; ``MiniMetroEnv.step_noop`` runs it
    alone where ``step`` would build the observation.
    """

    return np.array([station.overcrowding_ms for station in stations], dtype=np.int64)


def extra_arrays(
    mediator: Any, *, extended: bool, weekly_offers: bool
) -> Dict[str, Any]:
    """Overcrowding, tunnel and weekly NumPy arrays, only for the features in play."""

    if not extended:
        return {}
    stations: List[Any] = list(mediator.stations)
    arrays: Dict[str, Any] = {
        "station_overcrowding_ms": overcrowding_ms_array(stations),
        "station_overcrowding_threshold": np.array(
            [overcrowding_threshold(mediator, station) for station in stations],
            dtype=np.int64,
        ),
    }
    if mediator.num_tunnels is not None:
        arrays["tunnels"] = np.array(
            [
                mediator.num_tunnels,
                mediator.consumed_tunnels,
                mediator.available_tunnels,
            ],
            dtype=np.int64,
        )
    if weekly_offers:
        arrays["station_is_interchange"] = np.array(
            [int(is_interchange(station)) for station in stations], dtype=np.int64
        )
        arrays["weekly_state"] = np.array(
            [
                mediator.week_index,
                int(mediator.is_week_boundary_pending),
                mediator.interchange_inventory,
            ],
            dtype=np.int64,
        )
        arrays["weekly_offer_kinds"] = np.array(
            [OFFER_KIND_CODES[offer.kind.value] for offer in mediator.current_offers],
            dtype=np.int64,
        )
    return arrays
