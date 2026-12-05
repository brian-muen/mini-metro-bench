"""Replay a v9 expert record and verify it reproduces the game it recorded."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Tuple

from env import MiniMetroEnv
from harness.records.record import STATE_FIELDS, ExpertRecord
from maps import resolve_map
from state_digest import state_summary


def build_replay_env(record: ExpertRecord) -> MiniMetroEnv:
    """The env a record was played on: its preset, its map, its default ``dt_ms``."""

    return MiniMetroEnv(
        dt_ms=record.dt_ms,
        reward_mode=record.reward_mode,
        rules_preset=record.rules_preset,
        map_definition=resolve_map(record.map_id, record.map_definition_version),
    )


def _check_env(record: ExpertRecord, env: MiniMetroEnv) -> None:
    preset = getattr(getattr(env, "rules_preset", None), "name", None)
    if preset != record.rules_preset:
        raise ValueError(
            f"the record was played under rules preset {record.rules_preset!r} but the "
            f"env passed in has {preset!r}; pass env=None to build the right one, or "
            f"construct it with MiniMetroEnv(rules_preset={record.rules_preset!r})"
        )
    default_dt = getattr(env, "dt_ms_default", None)
    if default_dt != record.dt_ms:
        raise ValueError(
            f"the record was played with a default dt_ms of {record.dt_ms!r} (calls "
            f"with dt_ms=None use it) but the env passed in has {default_dt!r}, so the "
            f"replay would advance different amounts of time; pass env=None to build "
            f"the right one, or construct it with MiniMetroEnv(dt_ms={record.dt_ms!r}, "
            f"rules_preset={record.rules_preset!r})"
        )


def _start(
    record: ExpertRecord, env: MiniMetroEnv | None
) -> Tuple[MiniMetroEnv, Dict[str, Any]]:
    """The env reset onto the recorded seed and map, and its first observation."""

    if env is None:
        env = build_replay_env(record)
    else:
        _check_env(record, env)
    observation = env.reset(
        seed=record.seed,
        map_definition=resolve_map(record.map_id, record.map_definition_version),
    )
    return env, observation


def iter_expert_observations(
    record: ExpertRecord,
    *,
    env: MiniMetroEnv | None = None,
    max_steps: int | None = None,
) -> Iterator[Dict[str, Any]]:
    """The reset observation, then the observation after each recorded call."""

    env, observation = _start(record, env)
    yield observation
    calls = record.calls if max_steps is None else record.calls[:max_steps]
    for call in calls:
        observation = env.step(deepcopy(call.action), dt_ms=call.dt_ms)[0]
        yield observation


def replay_expert_deliveries(
    record: ExpertRecord,
    *,
    env: MiniMetroEnv | None = None,
    max_steps: int | None = None,
) -> int:
    """Replay a record and return its delivered-passenger total."""

    last = None
    for observation in iter_expert_observations(record, env=env, max_steps=max_steps):
        last = observation
    return int(last["structured"]["deliveries"])


@dataclass(frozen=True)
class Divergence:
    """Where a replay first stopped matching its record."""

    kind: str  # "action_ok" | "state" | "exception"
    message: str
    # 0-based index of the call that diverged (action_ok / exception), else None.
    call_index: int | None = None
    # State divergences: the diverging call lies in calls [window[0], window[1]).
    window: Tuple[int, int] | None = None
    mismatches: Tuple[Tuple[str, Any, Any], ...] = ()


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    calls: int
    divergence: Divergence | None
    final_state: Dict[str, Any] | None

    def describe(self) -> str:
        if self.divergence is not None:
            return f"DIVERGED: {self.divergence.message}"
        state = self.final_state or {}
        return (
            f"OK: {self.calls} calls replayed; deliveries {state.get('deliveries')}, "
            f"time_ms {state.get('time_ms')}, steps {state.get('steps')}, "
            f"game_over {state.get('game_over')}, {state.get('digest')}"
        )


def _mismatches(
    expected: Dict[str, Any], actual: Dict[str, Any]
) -> Tuple[Tuple[str, Any, Any], ...]:
    return tuple(
        (name, expected.get(name), actual.get(name))
        for name in STATE_FIELDS
        if expected.get(name) != actual.get(name)
    )


def _describe_mismatches(mismatches: Tuple[Tuple[str, Any, Any], ...]) -> str:
    return "; ".join(
        "the state digest differs"
        if name == "digest"
        else f"{name}: record {expected!r}, replay {actual!r}"
        for name, expected, actual in mismatches
    )


def _call_text(record: ExpertRecord, index: int) -> str:
    call = record.calls[index]
    return f"{json.dumps(call.action)} dt_ms={call.dt_ms}"


def _state_divergence(
    where: str,
    window: Tuple[int, int],
    mismatches: Tuple[Tuple[str, Any, Any], ...],
) -> Divergence:
    return Divergence(
        "state",
        f"{where}, so the divergence is in calls {window[0]}..{window[1] - 1} "
        f"({_describe_mismatches(mismatches)})",
        window=window,
        mismatches=mismatches,
    )


def verify_record(
    record: ExpertRecord, *, on_action: Callable | None = None
) -> VerificationResult:
    """Replay ``record`` on a fresh env and compare it with what it recorded.

    Every call's accept/reject outcome is checked as it runs, every stored checkpoint
    when reached, and the final state at the end. The first difference is returned as
    a ``Divergence`` that names the call, or the window of calls between the last
    matching checkpoint and the first differing one.

    Optional on_action(index, call, before, after) receives isolated snapshots for
    non-noop actions during the same verification pass. Collected samples remain
    provisional until the returned result is ok; observers cannot change live state.
    """

    total = len(record.calls)
    checkpoints: List[Dict[str, Any]] = list(record.checkpoints)
    next_checkpoint = 0
    last_matched = 0
    index: int | None = None  # the call being run, set BEFORE it runs
    env: MiniMetroEnv | None = None
    try:
        env, observation = _start(record, None)
        for index, call in enumerate(record.calls):
            before = observation
            observation, _, _, info = env.step(deepcopy(call.action), dt_ms=call.dt_ms)
            ok = bool(info.get("action_ok"))
            if ok != call.ok:
                reason = info.get("rejection")
                return VerificationResult(
                    False,
                    index + 1,
                    Divergence(
                        "action_ok",
                        f"call {index} of {total} ({_call_text(record, index)}): the "
                        f"record says the game {'accepted' if call.ok else 'rejected'}"
                        f" it but the replay {'accepted' if ok else 'rejected'} it"
                        + (f" ({reason})" if reason else "")
                        + "; the game state had already diverged by this call",
                        call_index=index,
                    ),
                    None,
                )
            if (
                on_action is not None
                and call.action is not None
                and call.action.get("type") != "noop"
            ):
                on_action(
                    index, deepcopy(call), deepcopy(before), deepcopy(observation)
                )
            done = index + 1
            if (
                next_checkpoint < len(checkpoints)
                and checkpoints[next_checkpoint]["call"] == done
            ):
                actual = state_summary(env.mediator)
                diff = _mismatches(checkpoints[next_checkpoint], actual)
                if diff:
                    return VerificationResult(
                        False,
                        done,
                        _state_divergence(
                            f"the replay first differs from the record at the "
                            f"checkpoint after call {done} of {total}",
                            (last_matched, done),
                            diff,
                        ),
                        actual,
                    )
                last_matched = done
                next_checkpoint += 1
        index = total  # past the last call: a failure now is in the final summary
        actual = state_summary(env.mediator)
    except Exception as error:  # noqa: BLE001 - any failure is a divergence
        if index is None:
            where, call_index = "before the first call", None
        elif index >= total:
            where, call_index = "while summarising the final state", None
        else:
            where = f"at call {index} ({_call_text(record, index)})"
            call_index = index
        return VerificationResult(
            False,
            0 if call_index is None else call_index,
            Divergence(
                "exception",
                f"the replay raised {type(error).__name__} {where}: {error}",
                call_index=call_index,
            ),
            None,
        )
    if next_checkpoint < len(checkpoints):
        return VerificationResult(
            False,
            total,
            Divergence(
                "state",
                f"checkpoint {next_checkpoint} (after call "
                f"{checkpoints[next_checkpoint].get('call')!r}) was never reached: "
                f"checkpoint calls must increase and lie within the {total} calls",
            ),
            actual,
        )
    diff = _mismatches(record.final_state, actual)
    if diff:
        return VerificationResult(
            False,
            total,
            _state_divergence(
                "the final state differs from the record",
                (last_matched, total),
                diff,
            ),
            actual,
        )
    return VerificationResult(True, total, None, actual)
