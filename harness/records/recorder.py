"""A driver-agnostic recorder: wrap a ``MiniMetroEnv`` and every step is recorded.

Any expert (the VLM harness, a scripted agent, a subagent issuing actions) plays through
``RecordingEnv`` exactly as it would through ``MiniMetroEnv`` and gets the same v9
record out. The wrapper forwards ``observe``, ``mediator`` and every other attribute
to the env, so a driver needs no change beyond constructing it.

One wrapper records one game. State changed behind its back (direct edits to
``env.mediator``) is not a recorded call; replay verification then reports a divergence.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Dict, Tuple

from env import MiniMetroEnv
from harness.records.record import Call, ExpertRecord, save_record
from maps import MapDefinition, resolve_map
from state_digest import state_summary

DEFAULT_CHECKPOINT_EVERY = 240
_SCALARS = (str, int, float, bool, type(None))


class _NotJson(Exception):
    pass


# Far shallower than where deepcopy itself would hit the recursion limit.
_MAX_DEPTH = 32


def _copy_json(value: Any, seen: set[int], depth: int = 0) -> Any:
    kind = type(value)
    if kind is dict or kind is list:
        if id(value) in seen or depth >= _MAX_DEPTH:
            raise _NotJson
        seen.add(id(value))
        depth += 1
        if kind is list:
            return [_copy_json(item, seen, depth) for item in value]
        if not all(type(key) is str for key in value):
            raise _NotJson
        return {key: _copy_json(item, seen, depth) for key, item in value.items()}
    if kind in _SCALARS:
        return value
    raise _NotJson


def _copy_action(action: Any) -> Any:
    """``deepcopy(action)``. A stored action is a fresh JSON tree (``json.loads``
    output, or the no-op literal): for a tree of dicts, lists and scalars with
    no container reached twice, copying the containers is that copy. Anything
    else, or anything nested deeper than ``_MAX_DEPTH``, gets ``deepcopy``
    itself (so a recursion error comes where it did)."""

    if type(action) is dict and len(action) == 1:
        ((key, value),) = action.items()
        if type(key) is str and type(value) is str:
            return {key: value}
    try:
        return _copy_json(action, set())
    except _NotJson:
        pass
    # Outside the handler, so deepcopy's hooks see no exception in flight.
    return deepcopy(action)


class RecordingEnv:
    # Attributes the wrapper owns; assigning any other name is refused (see __setattr__).
    _OWN = frozenset(
        {"env", "meta", "checkpoint_every", "_calls", "_checkpoints", "_seed", "_map"}
    )

    def __init__(
        self,
        env: MiniMetroEnv,
        *,
        meta: Dict[str, Any] | None = None,
        checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    ) -> None:
        if getattr(env, "rules_preset", None) is None:
            raise ValueError(
                "RecordingEnv needs an env built on a rules preset so the record can "
                "name the rules it replays under; construct it with "
                "MiniMetroEnv(rules_preset='mm-current-1')"
            )
        if type(checkpoint_every) is not int or checkpoint_every <= 0:
            raise ValueError(
                f"checkpoint_every must be a positive integer, got {checkpoint_every!r}"
            )
        try:
            json.dumps(meta or {}, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"meta must be plain JSON data ({error})") from error
        self.env = env
        self.meta = deepcopy(meta) if meta else {}
        self.checkpoint_every = checkpoint_every
        self._calls: list[Call] = []
        self._checkpoints: list[Dict[str, Any]] = []
        self._seed: int | None = None
        self._map: MapDefinition | None = None

    def __getattr__(self, name: str) -> Any:
        # Only reached for names the wrapper lacks: mediator, weekly_offers, ...
        if name == "env":
            raise AttributeError(name)
        if name == "step_legacy_auto_assignment":
            raise AttributeError(
                "RecordingEnv does not record step_legacy_auto_assignment, so it "
                "cannot be used through the wrapper; v9 records use env.step only"
            )
        return getattr(self.env, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self._OWN:
            raise AttributeError(
                f"cannot set {name!r} on a RecordingEnv: the assignment would land on "
                f"the wrapper and not the env. Set it on the wrapped env before "
                f"wrapping it (or construct MiniMetroEnv with it); changing a game "
                f"setting behind a recorded game makes the replay diverge"
            )
        object.__setattr__(self, name, value)

    def reset(
        self, seed: int | None = None, *, map_definition: MapDefinition | None = None
    ) -> Dict[str, Any]:
        if self._seed is not None:
            raise ValueError(
                "RecordingEnv records exactly one game and has already been reset; "
                "wrap a fresh MiniMetroEnv in a new RecordingEnv for the next game"
            )
        if type(seed) is not int:
            raise ValueError(
                f"RecordingEnv.reset needs an integer seed, got {seed!r}: a game "
                "without one cannot be replayed"
            )
        observation = self.env.reset(seed=seed, map_definition=map_definition)
        built = self.env.mediator.map_definition
        try:
            registered = resolve_map(built.map_id, built.map_definition_version)
        except ValueError as error:
            raise ValueError(
                f"cannot record a game on map {built.map_id!r}@"
                f"{built.map_definition_version}: {error}"
            ) from error
        if registered != built:
            raise ValueError(
                f"cannot record a game on a modified {built.map_id!r}@"
                f"{built.map_definition_version} map: a record stores only the map "
                "identity and replays on the registered definition, so use a map "
                "from maps.py unchanged"
            )
        self._seed = seed
        self._map = built
        return observation

    def step(
        self, action: Dict[str, Any] | None = None, dt_ms: int | None = None
    ) -> Tuple[Dict[str, Any], int, bool, Dict[str, Any]]:
        self._check_step(dt_ms)
        stored = self._json_action(action)
        result = self.env.step(deepcopy(stored), dt_ms=dt_ms)
        self._record(stored, dt_ms, result[3])
        return result

    def step_noop(self, dt_ms: int | None = None) -> Tuple[int, bool, Dict[str, Any]]:
        """Record exactly what ``step({"type": "noop"}, dt_ms)`` records, minus the
        observation (see ``MiniMetroEnv.step_noop``)."""

        self._check_step(dt_ms)
        result = self.env.step_noop(dt_ms)
        self._record({"type": "noop"}, dt_ms, result[2])
        return result

    def _record(
        self, stored: Dict[str, Any] | None, dt_ms: int | None, info: Dict[str, Any]
    ) -> None:
        self._calls.append(Call(stored, dt_ms, bool(info.get("action_ok"))))
        if len(self._calls) % self.checkpoint_every == 0:
            self._checkpoints.append(self._summary())

    def _check_step(self, dt_ms: Any) -> None:
        if self._seed is None:
            raise ValueError(
                "call RecordingEnv.reset(seed=<int>) before step(): the record "
                "starts from the reset"
            )
        if dt_ms is not None and (type(dt_ms) is not int or dt_ms < 0):
            raise ValueError(
                f"dt_ms must be None (the env default) or a nonnegative integer of "
                f"milliseconds, got {dt_ms!r}"
            )

    def _summary(self) -> Dict[str, Any]:
        return {"call": len(self._calls), **state_summary(self.env.mediator)}

    @staticmethod
    def _json_action(action: Any) -> Dict[str, Any] | None:
        if action is None:
            return None
        try:
            stored = json.loads(json.dumps(action, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"cannot record action {action!r}: it must be plain JSON data "
                f"({error}); pass dicts of str/int/float/bool/list/None"
            ) from error
        if type(stored) is not dict or "type" not in stored:
            raise ValueError(
                f"cannot record action {action!r}: an action is a dict with a 'type' "
                "(or None for a no-op)"
            )
        return stored

    def record(self) -> ExpertRecord:
        """The record of the game so far (callable at any point, repeatedly)."""

        if self._seed is None or self._map is None:
            raise ValueError("nothing to record: call reset(seed=<int>) first")
        checkpoints = deepcopy(self._checkpoints)
        final = self._summary()
        if self._calls and (
            not checkpoints or checkpoints[-1]["call"] != final["call"]
        ):
            checkpoints.append(final)
        return ExpertRecord(
            rules_preset=self.env.rules_preset.name,
            seed=self._seed,
            dt_ms=self.env.dt_ms_default,
            map_id=self._map.map_id,
            map_definition_version=self._map.map_definition_version,
            calls=[Call(_copy_action(c.action), c.dt_ms, c.ok) for c in self._calls],
            checkpoints=checkpoints,
            final_state={k: v for k, v in final.items() if k != "call"},
            reward_mode=self.env.reward_mode,
            meta=deepcopy(self.meta),
        )

    def save(self, path: Any) -> ExpertRecord:
        record = self.record()
        save_record(record, path)
        return record
