"""A run-independent digest of a game's full state, for replay verification.

The digest hashes the strict save document (``save_game.serialize_game``, schema v6),
which covers everything a game's future depends on: stations and their overcrowding
timers, passengers, paths, metros, travel plans, spawn timers, the weekly calendar's
pending offers, the Interchange inventory and stations, the tunnel bonus, and both RNG
states. Entity ids are random per run (shortuuid), so each is replaced by its ordinal
in first-appearance order before hashing; two runs of the same game then hash equal.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import accel
from save_game import serialize_game

_digest_kernel = accel.load("digest")

# shortuuid's alphabet (no 0, 1, I, O, l) and fixed id length.
_ENTITY_ID = re.compile(
    r"(Station|Passenger|Path|Metro|Carriage)-[2-9A-HJ-NP-Za-km-z]{22}"
)
_WHOLE_ENTITY_ID = re.compile(
    r"(?:Station|Passenger|Path|Metro|Carriage)-[2-9A-HJ-NP-Za-km-z]{22}"
)


def _digest_extras(mediator: Any) -> dict[str, Any]:
    """Fields the save document does not hold and the digest still has to see.

    A scheduled map opens stations at drawn steps the save does not record.
    Unscheduled games add nothing, so their digests are unchanged.
    """

    extras: dict[str, Any] = {}
    unlock_steps = getattr(mediator, "station_unlock_steps", ())
    if unlock_steps:
        extras["stationUnlockSteps"] = list(unlock_steps)
    demand = getattr(mediator, "london_demand", None)
    if demand is not None:
        extras["londonDemand"] = demand.checkpoint()
        extras["unboundedQueues"] = [
            getattr(station, "unbounded_waiting", False)
            for station in mediator.all_stations
        ]
    from state_digest_original import original_state

    extras.update(original_state(mediator))
    return extras


def _kernel_document(raw: dict[str, Any]) -> str | None:
    shipped = _shipped() if _digest_kernel is not None else ()
    if len(shipped) != len(_SHIPPED) or not accel.same_objects(shipped, _SHIPPED):
        return None
    return _digest_kernel.canonical(
        raw, _ENTITY_ID, _ordinal, json.encoder.encode_basestring_ascii, _HOOK_DEPTH
    )


def canonical_state_document(mediator: Any) -> str:
    """The save document as JSON text with entity ids replaced by ordinals."""

    extras = _digest_extras(mediator)
    # A played capture is already plain JSON, so the hash skips the copy and the
    # schema walk. Anything the kernel declines is coerced and validated as before.
    raw = serialize_game(mediator, check=False)
    raw.update(extras)
    document = _kernel_document(raw)
    if document is not None:
        return document
    raw = serialize_game(mediator)
    raw.update(extras)
    document = _kernel_document(raw)
    if document is not None:
        return document
    text = json.dumps(raw, allow_nan=False)
    # findall and sub see the same matches, so ordinals follow first appearance.
    ordinals = {
        entity_id: f"{entity_id.partition('-')[0]}#{index}"
        for index, entity_id in enumerate(dict.fromkeys(_WHOLE_ENTITY_ID.findall(text)))
    }
    substituted = _ENTITY_ID.sub(lambda match: ordinals[match.group(0)], text)
    try:
        if not _shallow(extras, _HOOK_DEPTH):
            raise _Unsortable
        document = json.loads(substituted, object_hook=_sort_path_ids)
    except _Unsortable:
        document = _sort_id_sets(json.loads(substituted))
    # Key order is game-determined but irrelevant to equality: sort it away.
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def _ordinal(entity_id: str) -> int:
    return int(entity_id.rpartition("#")[2])


class _Unsortable(Exception):
    """A document the decode hook must leave to ``_sort_id_sets``."""


# The walk recurses once per nesting level, and the strict save document's depth
# is fixed by its schema, so extras nested deeper than this (or holding container
# subclasses) take the walk and hit RecursionError where it always did. A caller
# already within a few dozen frames of the recursion limit is outside this: the
# walk's stack there was the caller's, not the document's.
_HOOK_DEPTH = 32
_CONTAINERS = (dict, list, tuple)


def _shallow(value: Any, depth: int) -> bool:
    """Whether ``value`` is a scalar, or exact dicts, lists and tuples at most
    ``depth`` levels deep (a container subclass could iterate unlike ``json``)."""

    kind = type(value)
    if kind is dict:
        items = value.values()
    elif kind is list or kind is tuple:
        items = value
    else:
        return not issubclass(kind, _CONTAINERS)
    return depth > 0 and all(
        _shallow(item, depth - 1)
        for item in items
        if issubclass(type(item), _CONTAINERS)
    )


def _sort_path_ids(node: dict[str, Any]) -> dict[str, Any]:
    """``_sort_id_sets`` for one object, as a ``json.loads`` hook.

    The hook also sees objects a duplicate key later discards and nested objects
    the walk never reaches, so a failed sort aborts the decode for that walk,
    which keeps its result or error. A sort that succeeds holds only ordinal
    strings, never objects, so it either is one the walk makes or lands in a
    discarded value, which the result does not keep.
    """

    value = node.get("pathIds")
    if isinstance(value, list):
        try:
            node["pathIds"] = sorted(value, key=_ordinal)
        except Exception as error:
            raise _Unsortable from error
    return node


def _sort_id_sets(node: Any) -> Any:
    """Re-sort id SETS by ordinal.

    ``save_game`` serialises a travel-plan node's ``pathIds`` sorted by the random raw
    id, so that order is run-dependent; it is a set, so sort it by the ordinals the
    ids were replaced with (first-appearance order in the entity lists, which is
    game-determined).
    """

    if isinstance(node, dict):
        return {
            key: sorted(value, key=_ordinal)
            if key == "pathIds" and isinstance(value, list)
            else _sort_id_sets(value)
            if isinstance(value, (dict, list))
            else value
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _sort_id_sets(item) if isinstance(item, (dict, list)) else item
            for item in node
        ]
    return node


def _shipped() -> tuple[Any, ...]:
    functions = (
        _ordinal,
        _sort_path_ids,
        _sort_id_sets,
        _shallow,
        json.dumps,
        json.loads,
    )
    keyword_defaults = [
        item
        for function in functions
        for item in (getattr(function, "__kwdefaults__", None) or {}).items()
    ]
    return (
        _ENTITY_ID,
        _WHOLE_ENTITY_ID,
        *functions,
        *(getattr(function, "__code__", None) for function in functions),
        *(getattr(function, "__defaults__", None) for function in functions),
        *(part for item in keyword_defaults for part in item),
    )


# The kernel reproduces canonical_state_document with these functions, their
# code and their defaults; any replaced runs the Python.
_SHIPPED = _shipped()


def state_digest(mediator: Any) -> str:
    """``sha256:<hex>`` of the canonical state document."""

    payload = canonical_state_document(mediator).encode("ascii")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def state_summary(mediator: Any) -> dict[str, Any]:
    """The state fields an expert record stores and replay verification compares."""

    return {
        "deliveries": mediator.deliveries,
        "time_ms": mediator.time_ms,
        "steps": mediator.steps,
        "game_over": mediator.is_game_over,
        "digest": state_digest(mediator),
    }
