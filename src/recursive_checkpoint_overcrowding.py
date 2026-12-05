"""Checkpoint v5 game-over state: the rule, its overcrowding limits, and timers.

Schema v5 is v4 plus the game-over rule (``progression.game_over_rule``), the
station overcrowding threshold and limit (``progression.limits``), each pooled
station's ``overcrowding_ms``, the station that ended an overcrowding game
(``progression.overcrowded_station_index``), and the matching structured
observation fields. v1-v4 predate the rule; they normalize to the legacy
``overdue_passengers`` rule with every timer at zero.
"""

from __future__ import annotations

from typing import Any, Sequence

from config import (
    game_over_rules,
    station_overcrowding_limit_ms,
    station_overcrowding_threshold,
)

LEGACY_GAME_OVER_RULE = "overdue_passengers"
OVERCROWDING_RULE = "overcrowding"
_LIMIT_KEYS = ("station_overcrowding_threshold", "station_overcrowding_limit_ms")
_STRUCTURED_KEYS = {"rule", "threshold", "limit_ms"}


def require_representable_overcrowding(
    mediator: Any, stations: Sequence[Any], schema_version: int
) -> None:
    """Refuse a pre-v5 checkpoint that would silently drop overcrowding state."""

    for station in stations:
        if station.overcrowding_ms:
            raise ValueError(
                f"checkpoint v{schema_version} cannot encode station "
                f"{station.id} overcrowding_ms {station.overcrowding_ms}; request "
                "schema_version 5, which records the game-over rule and timers"
            )
    if getattr(mediator, "overcrowded_station", None) is not None:
        raise ValueError(
            f"checkpoint v{schema_version} cannot encode the station that ended an "
            "overcrowding game; request schema_version 5"
        )


def project_structured(normalized: dict[str, Any], structured: dict[str, Any]) -> None:
    """Add the observation's overcrowding fields to a v5 structured projection."""

    for target, source in zip(
        normalized["stations"], structured["stations"], strict=True
    ):
        target["overcrowding_ms"] = source["overcrowding_ms"]
    normalized["overcrowding"] = dict(structured["overcrowding"])


def project_runtime(
    checkpoint: dict[str, Any],
    mediator: Any,
    stations: Sequence[Any],
    station_index: dict[int, int],
) -> None:
    """Add the live game-over rule, limits, and timers to a v5 checkpoint."""

    for record, station in zip(checkpoint["stationPool"], stations, strict=True):
        record["overcrowding_ms"] = station.overcrowding_ms
    progression = checkpoint["progression"]
    progression["game_over_rule"] = mediator.game_over_rule
    overcrowded = mediator.overcrowded_station
    progression["overcrowded_station_index"] = (
        None if overcrowded is None else station_index.get(id(overcrowded))
    )
    limits = progression["limits"]
    limits["station_overcrowding_threshold"] = mediator.station_overcrowding_threshold
    limits["station_overcrowding_limit_ms"] = mediator.station_overcrowding_limit_ms


def reject_overcrowding_fields(checkpoint: dict[str, Any]) -> None:
    """Refuse a v1-v4 checkpoint that already declares v5 game-over fields."""

    version = checkpoint.get("schemaVersion")
    progression = checkpoint.get("progression")
    if type(progression) is dict:
        for key in ("game_over_rule", "overcrowded_station_index"):
            if key in progression:
                raise ValueError(
                    f"checkpoint v{version} declares progression.{key}, which only "
                    "schema v5 records"
                )
        limits = progression.get("limits")
        if type(limits) is dict:
            for key in _LIMIT_KEYS:
                if key in limits:
                    raise ValueError(
                        f"checkpoint v{version} declares progression.limits.{key}, "
                        "which only schema v5 records"
                    )
    structured = checkpoint.get("structured")
    if type(structured) is dict and "overcrowding" in structured:
        raise ValueError(
            f"checkpoint v{version} declares structured.overcrowding, which only "
            "schema v5 records"
        )
    for label in ("stationPool", "structured.stations"):
        container = checkpoint if label == "stationPool" else structured
        key = label.rsplit(".", 1)[-1]
        records = container.get(key) if type(container) is dict else None
        for index, record in enumerate(records if type(records) is list else ()):
            if type(record) is dict and "overcrowding_ms" in record:
                raise ValueError(
                    f"checkpoint v{version} declares {label}[{index}].overcrowding_ms, "
                    "which only schema v5 records"
                )


def upgrade_v4_to_v5(normalized: dict[str, Any]) -> None:
    """Give a validated v4 checkpoint the legacy rule and zero timers."""

    progression = normalized["progression"]
    progression["game_over_rule"] = LEGACY_GAME_OVER_RULE
    progression["overcrowded_station_index"] = None
    limits = progression["limits"]
    limits["station_overcrowding_threshold"] = station_overcrowding_threshold
    limits["station_overcrowding_limit_ms"] = station_overcrowding_limit_ms
    for record in normalized["stationPool"]:
        record["overcrowding_ms"] = 0
    structured = normalized["structured"]
    for record in structured["stations"]:
        record["overcrowding_ms"] = 0
    structured["overcrowding"] = {
        "rule": LEGACY_GAME_OVER_RULE,
        "threshold": station_overcrowding_threshold,
        "limit_ms": station_overcrowding_limit_ms,
    }
    normalized["schemaVersion"] = 5


def _timer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(
            f"checkpoint {label} must be a nonnegative integer of milliseconds; "
            f"got {value!r}"
        )
    return value


def validate_overcrowding_v5(checkpoint: dict[str, Any]) -> None:
    """Check the v5 game-over fields against each other and the game state."""

    progression = checkpoint["progression"]
    limits = progression["limits"]
    rule = progression.get("game_over_rule")
    if rule not in game_over_rules:
        raise ValueError(
            f"checkpoint progression.game_over_rule {rule!r} is not one of "
            f"{', '.join(repr(item) for item in game_over_rules)}"
        )
    for key in _LIMIT_KEYS:
        value = limits.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"checkpoint progression.limits.{key} must be a positive integer; "
                f"got {value!r}"
            )
    limit_ms = limits["station_overcrowding_limit_ms"]
    pool = checkpoint["stationPool"]
    timers = [
        _timer(
            record.get("overcrowding_ms") if type(record) is dict else None,
            f"stationPool[{index}].overcrowding_ms",
        )
        for index, record in enumerate(pool)
    ]
    for index, (record, timer) in enumerate(zip(pool, timers, strict=True)):
        if timer and (rule != OVERCROWDING_RULE or not record.get("active")):
            raise ValueError(
                f"checkpoint stationPool[{index}].overcrowding_ms is {timer} but "
                + (
                    f"the {rule!r} rule keeps every timer at 0"
                    if rule != OVERCROWDING_RULE
                    else "the station is not active, and only active stations "
                    "accumulate overcrowding"
                )
            )
    overcrowded = progression.get("overcrowded_station_index")
    expired = [index for index, timer in enumerate(timers) if timer >= limit_ms]
    if overcrowded is not None:
        if type(overcrowded) is not int or not 0 <= overcrowded < len(pool):
            raise ValueError(
                "checkpoint progression.overcrowded_station_index must be null or a "
                f"stationPool index below {len(pool)}; got {overcrowded!r}"
            )
        if overcrowded not in expired or not progression.get("is_game_over"):
            raise ValueError(
                f"checkpoint progression.overcrowded_station_index {overcrowded} "
                f"names a station that has not reached the {limit_ms} ms limit "
                "in a finished game"
            )
    elif expired and rule == OVERCROWDING_RULE:
        raise ValueError(
            f"checkpoint stationPool[{expired[0]}] reached the {limit_ms} ms "
            "overcrowding limit but progression.overcrowded_station_index is null"
        )
    structured = checkpoint["structured"]
    summary = structured.get("overcrowding")
    expected = {
        "rule": rule,
        "threshold": limits["station_overcrowding_threshold"],
        "limit_ms": limit_ms,
    }
    if type(summary) is not dict or set(summary) != _STRUCTURED_KEYS:
        raise ValueError(
            "checkpoint structured.overcrowding must hold exactly "
            f"{sorted(_STRUCTURED_KEYS)}"
        )
    if summary != expected:
        raise ValueError(
            f"checkpoint structured.overcrowding {summary!r} disagrees with "
            f"progression {expected!r}"
        )
    active = checkpoint["topology"]["active_station_indices"]
    stations = structured["stations"]
    if len(stations) != len(active):
        raise ValueError(
            f"checkpoint structured.stations has {len(stations)} entries but "
            f"topology.active_station_indices has {len(active)}"
        )
    for index, (record, pool_index) in enumerate(zip(stations, active, strict=True)):
        observed = _timer(
            record.get("overcrowding_ms") if type(record) is dict else None,
            f"structured.stations[{index}].overcrowding_ms",
        )
        if type(pool_index) is not int or not 0 <= pool_index < len(pool):
            raise ValueError(
                f"checkpoint topology.active_station_indices[{index}] {pool_index!r} "
                f"is not a stationPool index below {len(pool)}"
            )
        if observed != timers[pool_index]:
            raise ValueError(
                f"checkpoint structured.stations[{index}].overcrowding_ms {observed} "
                f"disagrees with stationPool[{pool_index}].overcrowding_ms "
                f"{timers[pool_index]}"
            )
