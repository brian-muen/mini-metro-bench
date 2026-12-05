"""Agent-play record v9: a lossless, replayable expert game on a rules preset.

Where v1-v8 records store a list of actions (and refuse weekly-offer games), a v9
record stores the rules preset, the seed, the env's default ``dt_ms`` and EVERY
``env.step`` call in order: the action (or ``None``) and the ``dt_ms`` argument, with
whether the game accepted it. Weekly ``choose_offer`` / ``place_interchange`` actions
are ordinary calls, so a weekly game replays exactly. The record also carries the
final-state summary (and periodic checkpoints) that replay verification checks.

The JSON file is a strict, closed schema; consecutive identical calls (a driver idling
a turn away) are stored run-length encoded with ``"n"`` and expand on load.
"""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List

from agent_play_schema import PLAYTHROUGH_RECORD_SCHEMA_V9
from rules_presets import resolve_rules_preset

EXPERT_RECORD_SCHEMA = PLAYTHROUGH_RECORD_SCHEMA_V9
# The checkpoint/final-state fields compared by replay verification, in report order.
STATE_FIELDS = ("deliveries", "time_ms", "steps", "game_over", "digest")
_TOP_KEYS = {
    "schema",
    "rules_preset",
    "seed",
    "dt_ms",
    "reward_mode",
    "map_id",
    "map_definition_version",
    "calls",
    "checkpoints",
    "final_state",
    "meta",
}
_CALL_KEYS = {"action", "dt_ms", "ok", "n"}
# A loader bound: a hand-edited "n" must not be able to expand a tiny file into memory
# exhaustion. A 30-minute game is ~110k calls.
MAX_CALLS = 5_000_000


@dataclass(frozen=True)
class Call:
    """One ``env.step(action, dt_ms)`` call and whether the game accepted the action."""

    action: Dict[str, Any] | None
    dt_ms: int | None
    ok: bool


@dataclass
class ExpertRecord:
    rules_preset: str
    seed: int
    dt_ms: int | None
    map_id: str
    map_definition_version: int
    calls: List[Call] = field(default_factory=list)
    # Each: {"call": calls-made-so-far, **state summary}; the last equals final_state.
    checkpoints: List[Dict[str, Any]] = field(default_factory=list)
    final_state: Dict[str, Any] = field(default_factory=dict)
    reward_mode: str = "deliveries"
    meta: Dict[str, Any] = field(default_factory=dict)
    schema: str = EXPERT_RECORD_SCHEMA

    @property
    def reward_contract(self) -> str:
        return self.reward_mode


def is_expert_record(record: object) -> bool:
    return getattr(record, "schema", None) == EXPERT_RECORD_SCHEMA


def _fail(message: str) -> None:
    raise ValueError(f"invalid expert record: {message}")


def _plain_noop(call: Call) -> tuple[int | None, bool] | None:
    """``(dt_ms, ok)`` when they alone fix the call's JSON text: a ``{"type":
    "noop"}`` action with an exact int or None ``dt_ms`` and a bool ``ok``."""

    action, dt_ms, ok = call.action, call.dt_ms, call.ok
    if type(action) is not dict or len(action) != 1:
        return None
    ((key, value),) = action.items()
    if (
        type(key) is str
        and key == "type"
        and type(value) is str
        and value == "noop"
        and (dt_ms is None or type(dt_ms) is int)
        and type(ok) is bool
    ):
        return dt_ms, ok
    return None


def _encode_calls(calls: List[Call]) -> List[Dict[str, Any]]:
    encoded: List[Dict[str, Any]] = []
    previous = None
    # A plain no-op's text, encoded once per (dt_ms, ok).
    noop_texts: Dict[tuple[int | None, bool], str] = {}
    for call in calls:
        noop = _plain_noop(call)
        text = None if noop is None else noop_texts.get(noop)
        if text is None:
            # Compare the JSON text, not the values: 1, 1.0 and True are equal in
            # Python but are different recorded actions.
            text = json.dumps(
                {"action": call.action, "dt_ms": call.dt_ms, "ok": call.ok},
                allow_nan=False,
            )
            if noop is not None:
                noop_texts[noop] = text
        if encoded and text == previous:
            encoded[-1]["n"] = encoded[-1].get("n", 1) + 1
        else:
            encoded.append({"action": call.action, "dt_ms": call.dt_ms, "ok": call.ok})
            previous = text
    return encoded


def record_to_dict(record: ExpertRecord) -> Dict[str, Any]:
    return {
        "schema": record.schema,
        "rules_preset": record.rules_preset,
        "seed": record.seed,
        "dt_ms": record.dt_ms,
        "reward_mode": record.reward_mode,
        "map_id": record.map_id,
        "map_definition_version": record.map_definition_version,
        "calls": _encode_calls(record.calls),
        "checkpoints": record.checkpoints,
        "final_state": record.final_state,
        "meta": record.meta,
    }


def _decode_call(item: object, index: int) -> List[Call]:
    if type(item) is not dict or not {"action", "dt_ms", "ok"} <= set(item):
        _fail(f"calls[{index}] must be an object with action, dt_ms and ok")
    unknown = set(item) - _CALL_KEYS
    if unknown:
        _fail(f"calls[{index}] has unknown keys {sorted(unknown)}")
    action, dt_ms, ok, repeat = (
        item["action"],
        item["dt_ms"],
        item["ok"],
        item.get("n", 1),
    )
    if action is not None and (type(action) is not dict or "type" not in action):
        _fail(f"calls[{index}].action must be null or an object with a 'type'")
    if dt_ms is not None and (type(dt_ms) is not int or dt_ms < 0):
        _fail(f"calls[{index}].dt_ms must be null or a nonnegative integer")
    if type(ok) is not bool:
        _fail(f"calls[{index}].ok must be a boolean")
    if type(repeat) is not int or repeat < 1:
        _fail(f"calls[{index}].n must be a positive integer")
    return [Call(deepcopy(action), dt_ms, ok) for _ in range(repeat)]


def _state_summary(value: object, label: str) -> Dict[str, Any]:
    if type(value) is not dict or not set(STATE_FIELDS) <= set(value):
        _fail(f"{label} must be an object with {list(STATE_FIELDS)}")
    return value


def record_from_dict(document: object) -> ExpertRecord:
    if type(document) is not dict:
        _fail("the document must be a JSON object")
    if document.get("schema") != EXPERT_RECORD_SCHEMA:
        _fail(
            f"schema is {document.get('schema')!r}; this loader reads only "
            f"{EXPERT_RECORD_SCHEMA!r} (v1-v8 records are in-memory PlaythroughRecord "
            "objects and are replayed through agent_play)"
        )
    if set(document) != _TOP_KEYS:
        missing, unknown = _TOP_KEYS - set(document), set(document) - _TOP_KEYS
        _fail(
            f"keys must be exactly {sorted(_TOP_KEYS)}; missing {sorted(missing)}, "
            f"unknown {sorted(unknown)}"
        )
    preset = document["rules_preset"]
    resolve_rules_preset(preset)  # names the valid presets if it is unknown
    seed, dt_ms = document["seed"], document["dt_ms"]
    if type(seed) is not int:
        _fail(
            f"seed must be an integer (got {seed!r}); a game without one cannot replay"
        )
    if dt_ms is not None and (type(dt_ms) is not int or dt_ms < 0):
        _fail("dt_ms must be null or a nonnegative integer")
    if (
        not isinstance(document["map_id"], str)
        or type(document["map_definition_version"]) is not int
    ):
        _fail("map_id must be a string and map_definition_version an integer")
    calls_doc = document["calls"]
    if type(calls_doc) is not list:
        _fail("calls must be a list")
    calls: List[Call] = []
    for index, item in enumerate(calls_doc):
        repeat = item.get("n", 1) if type(item) is dict else 1
        if type(repeat) is int and len(calls) + repeat > MAX_CALLS:
            _fail(
                f"calls[{index}] would take the record past {MAX_CALLS} calls (a "
                f"30-minute game is about 110000); check its 'n' ({repeat!r})"
            )
        calls.extend(_decode_call(item, index))
    checkpoints = document["checkpoints"]
    if type(checkpoints) is not list:
        _fail("checkpoints must be a list")
    last = 0
    for index, checkpoint in enumerate(checkpoints):
        _state_summary(checkpoint, f"checkpoints[{index}]")
        at = checkpoint.get("call")
        if type(at) is not int or not last < at <= len(calls):
            _fail(
                f"checkpoints[{index}].call must be an increasing integer within "
                f"the {len(calls)} calls (got {at!r})"
            )
        last = at
    if not isinstance(document["reward_mode"], str):
        _fail(f"reward_mode must be a string, got {document['reward_mode']!r}")
    if type(document["meta"]) is not dict:
        _fail("meta must be an object")
    return ExpertRecord(
        rules_preset=preset,
        seed=seed,
        dt_ms=dt_ms,
        map_id=document["map_id"],
        map_definition_version=document["map_definition_version"],
        calls=calls,
        checkpoints=checkpoints,
        final_state=_state_summary(document["final_state"], "final_state"),
        reward_mode=document["reward_mode"],
        meta=document["meta"],
    )


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> Dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        _fail(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def dumps_record(record: ExpertRecord) -> str:
    return (
        json.dumps(record_to_dict(record), separators=(",", ":"), allow_nan=False)
        + "\n"
    )


def loads_record(text: str) -> ExpertRecord:
    def reject_constant(name: str) -> None:
        _fail(f"{name} is not valid JSON; records hold only finite numbers")

    try:
        document = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as error:
        _fail(f"not valid JSON ({error})")
    except RecursionError:
        _fail("not a record: the JSON is nested too deeply")
    return record_from_dict(document)


def save_record(record: ExpertRecord, path: str | os.PathLike[str]) -> None:
    """Write the record atomically (a crash never leaves half a record)."""

    payload = dumps_record(record)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def load_record(path: str | os.PathLike[str]) -> ExpertRecord:
    with open(path, encoding="utf-8") as handle:
        return loads_record(handle.read())
