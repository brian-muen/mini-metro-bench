"""Turn a verified v9 expert record into (structured state, expert action) samples.

A sample is one expert *decision point*: the observation just before a group of
consecutive non-noop calls (the VLM acts once per turn), the actions it took with
whether the game accepted each, and ``gap_ms``, the game time that then ran with no
action ("let time run") until the next decision. ``call_index`` is the number of
record calls to replay (``record.calls[:call_index]``) to rebuild exactly this state,
so BC reads the stored state and DAgger can branch or relabel from any decision.
The final decision's gap is the time left until the game ended.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from enum import Enum
from typing import Any, Dict, Iterator, List

from harness.records.record import ExpertRecord, dumps_record
from harness.records.replay import _start

DATASET_SCHEMA = "mini-metro-expert-samples-v1"
ATOMIC_DATASET_SCHEMA = "mini-metro-expert-actions-v2"


def indexed_state(structured: dict) -> dict:
    """Keep graph order/pointers, replacing session UUIDs with stable entity indices."""
    state = _jsonable(structured)
    aliases = {
        entity["id"]: f"{kind}:{index}"
        for kind in ("stations", "paths", "metros", "carriages", "passengers")
        for index, entity in enumerate(state.get(kind, []))
        if isinstance(entity.get("id"), str)
    }

    def replace(value):
        if isinstance(value, str):
            return aliases.get(value, value)
        if isinstance(value, list):
            return [replace(item) for item in value]
        if isinstance(value, dict):
            return {aliases.get(key, key): replace(item) for key, item in value.items()}
        return value

    return replace(state)


def atomic_sample(index, call, before, after) -> dict:
    """Capture one action; suitable as a verify_record observer result."""
    return {
        "call_index": index,
        "time_ms": int(before["structured"]["time_ms"]),
        "state": indexed_state(before["structured"]),
        "action": deepcopy(call.action),
        "accepted": call.ok,
        "action_duration_ms": int(after["structured"]["time_ms"])
        - int(before["structured"]["time_ms"]),
        "weekly_pending": bool(before["structured"].get("weekly", {}).get("pending")),
    }


def iter_atomic_samples(record: ExpertRecord) -> Iterator[Dict[str, Any]]:
    """One pre-action graph state per non-noop call, including rejection flags.

    A call index is a replay-prefix anchor for later expert relabeling. Adjacent
    actions have separate states, so e.g. assign_locomotive sees the newly created
    line. gap_ms describes actual simulation time after this action until the next.
    """
    env, observation = _start(record, None)
    pending = None
    for index, call in enumerate(record.calls):
        before = observation
        observation = env.step(deepcopy(call.action), dt_ms=call.dt_ms)[0]
        if _is_action(call.action):
            if pending is not None:
                pending["gap_ms"] = (
                    int(before["structured"]["time_ms"])
                    - pending["time_ms"]
                    - pending["action_duration_ms"]
                )
                yield pending
            pending = atomic_sample(index, call, before, observation)
    if pending is not None:
        pending["gap_ms"] = (
            int(observation["structured"]["time_ms"])
            - pending["time_ms"]
            - pending["action_duration_ms"]
        )
        yield pending


def write_atomic_samples(
    record: ExpertRecord,
    path: str,
    *,
    source: str = "",
    provenance: dict | None = None,
    samples: list[dict] | None = None,
) -> dict:
    """Write BC targets only for accepted actions; raw records retain rejections.

    Header provenance pins the raw replay and expert identity. This is expert-rollout
    data, not DAgger data: learner-state collection/relabeling is a later component.
    """
    origin = deepcopy(provenance or {})
    origin.setdefault(
        "record_sha256", hashlib.sha256(dumps_record(record).encode()).hexdigest()
    )
    rows = list(iter_atomic_samples(record)) if samples is None else deepcopy(samples)
    accepted = [row for row in rows if row["accepted"]]
    for index, row in enumerate(accepted):
        following = (
            accepted[index + 1]["time_ms"]
            if index + 1 < len(accepted)
            else int(record.final_state["time_ms"])
        )
        row["gap_ms"] = following - row["time_ms"] - row["action_duration_ms"]
    stats = {"samples": len(accepted), "rejected_actions": len(rows) - len(accepted)}
    header = {
        "schema": ATOMIC_DATASET_SCHEMA,
        "collection": "expert_rollout",
        "dagger_round": 0,
        "source": source,
        "provenance": origin,
        "rules_preset": record.rules_preset,
        "seed": record.seed,
        "map_id": record.map_id,
        "map_definition_version": record.map_definition_version,
        "dt_ms": record.dt_ms,
        "calls": len(record.calls),
        "final_state": record.final_state,
        "state_identity": "ordered entity indices; UUID references normalized to kind:index",
        **stats,
    }
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(header, allow_nan=False) + "\n")
        for row in accepted:
            row["sample_id"] = f"{origin['record_sha256']}:{row['call_index']}"
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return stats


def _is_action(action: Dict[str, Any] | None) -> bool:
    return action is not None and action.get("type") != "noop"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        # Shape types use the same integer codes as the observation's arrays.
        return int(value.value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def iter_decision_samples(record: ExpertRecord) -> Iterator[Dict[str, Any]]:
    """Replay ``record`` and yield one sample per decision point, in game order."""

    env, observation = _start(record, None)
    pending: Dict[str, Any] | None = None
    for index, call in enumerate(record.calls):
        if _is_action(call.action):
            if pending is None:
                pending = {
                    "call_index": index,
                    "time_ms": int(observation["structured"]["time_ms"]),
                    "state": _jsonable(deepcopy(observation["structured"])),
                    "actions": [],
                }
            pending["actions"].append({"action": call.action, "ok": call.ok})
        elif pending is not None:
            yield pending
            pending = None
        observation = env.step(deepcopy(call.action), dt_ms=call.dt_ms)[0]
        if pending is not None:
            pending["end_time_ms"] = int(observation["structured"]["time_ms"])
    if pending is not None:
        yield pending


def build_samples(record: ExpertRecord) -> List[Dict[str, Any]]:
    samples = list(iter_decision_samples(record))
    final_ms = int(record.final_state.get("time_ms", 0))
    for position, sample in enumerate(samples):
        following = (
            samples[position + 1]["time_ms"]
            if position + 1 < len(samples)
            else final_ms
        )
        sample["gap_ms"] = max(0, following - sample.pop("end_time_ms"))
        sample["weekly_pending"] = bool(
            sample["state"].get("weekly", {}).get("pending")
        )
    return samples


def write_samples(record: ExpertRecord, path: str, *, source: str = "") -> int:
    """Write ``path`` as JSON lines: a header, then one sample per line."""

    samples = build_samples(record)
    header = {
        "schema": DATASET_SCHEMA,
        "source": source,
        "rules_preset": record.rules_preset,
        "seed": record.seed,
        "map_id": record.map_id,
        "map_definition_version": record.map_definition_version,
        "dt_ms": record.dt_ms,
        "calls": len(record.calls),
        "samples": len(samples),
        "final_state": record.final_state,
    }
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(header, allow_nan=False) + "\n")
        for sample in samples:
            handle.write(json.dumps(sample, allow_nan=False) + "\n")
    return len(samples)
