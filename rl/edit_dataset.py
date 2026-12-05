"""Expert records -> single-step edit labels, each decomposition proven by replay.

Two envs replay a verified v9 record in lockstep. The reference env applies the
recorded calls; the edit env applies each accepted action as its edit sequence
(``edit_actions.decompose_action``), the intermediate edits with no time passing and
the last with the call's ``dt_ms``. Each kept action records how it verified:

- ``exact``: both envs' gameplay digests match after the call. The gameplay digest
  is the canonical state document (``state_digest``, which covers everything a
  game's future depends on) without station snap blips: ``create_path``'s drafting
  paints one per station while an edit sequence paints fewer, and only rendering
  and audio read them.
- ``network``: the digests differ but, after the call's time step, the network is
  identical (routes, loops, trains and carriages per line, fleet, tunnels, weekly
  state, Interchanges). Every network change makes the game re-plan passenger
  routes and draw from its RNG, so an action split into k edits re-plans k times
  instead of once. The decision is the same, but the game that follows is not:
  different plans board differently, so queues, riders and later spawns can
  diverge during that time step. This is a weaker guarantee than ``exact``, which
  is why each row records its level and training can filter on it.

Anything else (a different network, a rejected intermediate edit, an edit
``enumerate_edits`` would not list, or an action with no edit form) is counted with
its reason and excluded. After any non-exact call the edit env is rebuilt from the
record, so every row's state is on the expert's own trajectory or one edit from it.

Each row is one edit: the indexed structured state just before it, the edit, and
``gap_ms`` (0 between the edits of one action; after an action's last edit, the game
time until the next labelled decision).

``wait`` rows come from the VLM harness's ``turns.jsonl`` (or, for native-agent runs,
turns rebuilt from ``tools.jsonl`` by ``turns_from_tools``): each turn the expert took
no action becomes a ``wait`` at the exact expert state of that turn's decision, with
``gap_ms`` running to the next turn. Turns while a weekly offer is held are skipped
(time cannot run then), and a turn whose decision time matches no call boundary is
counted, not guessed. A run with neither log gets no wait rows.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from typing import Any, Dict, List, Tuple

from harness.records.record import ExpertRecord
from harness.records.replay import _start
from rl.dataset import indexed_state
from rl.edit_actions import (
    WAIT,
    EditConversionError,
    decompose_action,
    edit_action,
    enumerate_edits,
)
from state_digest import canonical_state_document

EDIT_DATASET_SCHEMA = "mini-metro-expert-edits-v5"  # v5: move_train labels


def gameplay_digest(mediator: Any) -> str:
    """``state_digest`` without render-only station snap blips."""

    document = json.loads(canonical_state_document(mediator))
    for station in document.get("stations", []):
        station.pop("snapBlips", None)
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("ascii")).hexdigest()


def network_signature(state: Dict[str, Any]) -> Dict[str, Any]:
    """What a player's action builds, without passenger plans or RNG position."""

    indexed = indexed_state(state)
    weekly = indexed.get("weekly") or {}
    return {
        "routes": [(p["station_ids"], p["is_looped"]) for p in indexed["paths"]],
        "trains": sorted(
            (m["path_id"], m["unassignment_queued"], len(m["carriage_ids"]))
            for m in indexed["metros"]
        ),
        "fleet": indexed["fleet"],
        "tunnels": indexed.get("tunnels"),
        "line_limits": indexed.get("line_limits"),
        "interchanges": [s.get("is_interchange") for s in indexed["stations"]],
        "weekly": {key: weekly.get(key) for key in ("week_index", "pending", "offers")}
        | {"inventory": (weekly.get("interchange") or {}).get("inventory")},
    }


def turns_from_tools(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn rows (as in ``turns.jsonl``) from a native-agent ``tools.jsonl``.

    A native agent decides between ``advance`` calls: each ``advance`` ends one turn,
    whose actions are those of every ``act`` since the previous ``advance`` and whose
    ``sim_time_ms`` is the game time the ``advance`` reached. An ``advance`` with no
    ``act`` before it is the agent choosing to wait.
    """

    turns, actions = [], []
    for call in calls:
        if call.get("name") == "act":
            actions += list((call.get("arguments") or {}).get("actions") or [])
        elif call.get("name") == "advance":
            turns.append({"sim_time_ms": int(call["sim_time_ms"]), "actions": actions})
            actions = []
    return turns


def idle_turns(turns: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """(decision ms, next decision ms) for each harness turn with no action; a turn
    row's ``sim_time_ms`` is the game time after that turn ran."""

    starts = [0] + [int(turn["sim_time_ms"]) for turn in turns]
    return [
        (starts[k], starts[k + 1])
        for k, turn in enumerate(turns)
        if not turn.get("actions")
    ]


def convert_record(
    record: ExpertRecord, turns: List[Dict[str, Any]] | None = None
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(rows, stats) for ``record``; ``turns`` (the harness log) adds wait rows."""

    reference, observation = _start(record, None)
    edit_env, _ = _start(record, None)
    rows: List[Dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    verified: Counter[str] = Counter()
    waits = idle_turns(turns) if turns else []
    wait_stats: Counter[str] = Counter()
    last_row: Dict[str, Any] | None = None
    for index, call in enumerate(record.calls):
        before = observation["structured"]
        now = int(before["time_ms"])
        while waits and waits[0][0] <= now:
            start, end = waits.pop(0)
            if start < now:
                wait_stats["unmatched"] += 1
            elif (before.get("weekly") or {}).get("pending"):
                wait_stats["skipped_offer_pending"] += 1
            else:
                if last_row is not None:
                    last_row["gap_ms"] = now - last_row.pop("_after_ms")
                    last_row = None
                rows.append(
                    {
                        "time_ms": now,
                        "state": indexed_state(before),
                        "edit": WAIT.to_dict(),
                        "call_index": index,
                        "edit_index": 0,
                        "edits_in_action": 1,
                        "verification": "exact",
                        "gap_ms": end - start,
                    }
                )
                wait_stats["rows"] += 1
        observation = reference.step(deepcopy(call.action), dt_ms=call.dt_ms)[0]
        labelled = call.ok and (call.action or {}).get("type", "noop") != "noop"
        if not labelled:
            edit_env.step(deepcopy(call.action), dt_ms=call.dt_ms)
            continue
        if last_row is not None:
            last_row["gap_ms"] = int(before["time_ms"]) - last_row.pop("_after_ms")
            last_row = None
        try:
            edits = decompose_action(call.action, before, observation["structured"])
        except EditConversionError as error:
            excluded[f"{call.action['type']}: {error}"] += 1
            edit_env.step(deepcopy(call.action), dt_ms=call.dt_ms)
            continue
        action_rows, problem = _apply_edits(edit_env, edits, call.dt_ms)
        level = None
        if problem is None:
            if gameplay_digest(edit_env.mediator) == gameplay_digest(
                reference.mediator
            ):
                level = "exact"
            elif network_signature(
                edit_env.observe()["structured"]
            ) == network_signature(observation["structured"]):
                level = "network"
            else:
                problem = "edit sequence built a different network"
        if level != "exact":
            edit_env = _replayed(record, index + 1)
        if problem is not None:
            excluded[f"{call.action['type']}: {problem}"] += 1
            continue
        verified[level] += 1
        for position, row in enumerate(action_rows):
            row.update(
                call_index=index,
                edit_index=position,
                edits_in_action=len(action_rows),
                verification=level,
                gap_ms=0,
            )
            rows.append(row)
        last_row = action_rows[-1]
        last_row["_after_ms"] = int(observation["structured"]["time_ms"])
    if last_row is not None:
        last_row["gap_ms"] = int(record.final_state["time_ms"]) - last_row.pop(
            "_after_ms"
        )
    if gameplay_digest(edit_env.mediator) != gameplay_digest(reference.mediator):
        raise RuntimeError(
            "edit replay ended in a different state from the reference replay; "
            "this is a converter bug, since every call was checked or resynchronised"
        )
    wait_stats["unmatched"] += len(waits)
    stats = {
        "edit_samples": len(rows),
        "wait_samples": wait_stats["rows"],
        "wait_turns_unmatched": wait_stats["unmatched"],
        "wait_turns_offer_pending": wait_stats["skipped_offer_pending"],
        "converted_actions": sum(verified.values()),
        "exact_actions": verified["exact"],
        "network_actions": verified["network"],
        "excluded_actions": sum(excluded.values()),
        "excluded_reasons": dict(sorted(excluded.items())),
    }
    return rows, stats


def write_edit_samples(
    record: ExpertRecord,
    path: str,
    *,
    source: str,
    provenance: Dict[str, Any],
    turns: List[Dict[str, Any]] | None = None,
    wait_source: str | None = None,
) -> Dict[str, Any]:
    """Write a header line then one JSON line per edit row; returns the stats."""

    rows, stats = convert_record(record, turns)
    header = {
        "schema": EDIT_DATASET_SCHEMA,
        "collection": "expert_rollout",
        "dagger_round": 0,
        "source": source,
        "provenance": provenance,
        "rules_preset": record.rules_preset,
        "seed": record.seed,
        "map_id": record.map_id,
        "map_definition_version": record.map_definition_version,
        "dt_ms": record.dt_ms,
        "calls": len(record.calls),
        "final_state": record.final_state,
        "state_identity": "ordered entity indices; UUID references normalized to kind:index",
        "wait_labels": (wait_source or "turns.jsonl") if turns else None,
        "verification": "rows carry exact (gameplay digest) or network (same routes, trains, fleet and weekly state) equivalence to the recorded action",
        **stats,
    }
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(header, allow_nan=False) + "\n")
        for row in rows:
            row["sample_id"] = (
                f"{provenance['record_sha256']}:{row['call_index']}:{row['edit_index']}"
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return stats


def _apply_edits(env: Any, edits: List[Any], dt_ms: int | None):
    """Apply edits in ``env``; (rows, None) or (rows, why it failed)."""

    rows = []
    for position, edit in enumerate(edits):
        state = env.observe()["structured"]
        if edit not in enumerate_edits(state):
            return (
                rows,
                f"edit {position + 1} of {len(edits)} ({edit.kind}) is not an enumerated candidate",
            )
        action = edit_action(edit, state)
        rows.append(
            {
                "time_ms": int(state["time_ms"]),
                "state": indexed_state(state),
                "edit": edit.to_dict(),
            }
        )
        if position < len(edits) - 1:
            ok = env.mediator.apply_action(deepcopy(action))
        else:
            ok = env.step(deepcopy(action), dt_ms=dt_ms)[3]["action_ok"]
        if not ok:
            return rows, f"edit {position + 1} of {len(edits)} ({edit.kind}) rejected"
    return rows, None


def _replayed(record: ExpertRecord, calls: int) -> Any:
    env, _ = _start(record, None)
    for call in record.calls[:calls]:
        env.step(deepcopy(call.action), dt_ms=call.dt_ms)
    return env
