"""Sampled and greedy games on ``CsimEnv`` for the existing PPO and GRPO trainer.

``step`` applies one edit and ``coast`` runs the 17/17/16 ms clock, stopping for a new station,
a week hold, or game over. A written record is a summary, not an expert replay.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from csim_env import _NATIVE_RULES, CsimEnv
from csim_graph import graph_action

from harness.game import DEFAULT_TURN_MS
from harness.prompt import MAX_ACTIONS_PER_TURN
from rl.graph import KIND_INDEX, SHOP_KINDS
from rl.grpo import distributions
from rl.grpo_rollout import Decision, Episode
from rl.model import collate
from rl.play import (
    MAX_TRIES,
    STALL_DECISIONS,
    GameResult,
    gap_ms,
    policy_ranker,
)


def open_env(rules_preset="mm-current-12"):
    """Open the native C world, preserving native presets like ``mini-metro-env``.

    Older presets (e.g. ``mm-current-6``) fall back to ``mm-current-12``; a
    checkpoint preset does not select a Python game.
    """

    if rules_preset is not None and not isinstance(rules_preset, str):
        raise ValueError(
            f"rules_preset must be a preset name or omitted, got {rules_preset!r}"
        )
    preset = rules_preset if rules_preset in _NATIVE_RULES else "mm-current-12"
    return CsimEnv(preset)


def play(policy, env, sampling_seed, max_ms, max_decisions, on_transition=None):
    """Play one already-reset game. Closes ``env`` before returning."""

    generator = torch.Generator().manual_seed(sampling_seed)
    steps = []
    rejected = 0
    streak = 0
    carry = 0
    step_index = 0
    graph_s = 0.0
    policy_s = 0.0
    coast_s = 0.0
    try:
        while (
            not env.lib.csim_game_over(env.world)
            and max_ms - env.lib.csim_time_ms(env.world) >= 17
            and len(steps) < max_decisions
        ):
            pending = bool(env.lib.csim_week_pending(env.world))
            graph_started = time.perf_counter()
            graph = env.graph()
            graph_s += time.perf_counter() - graph_started
            policy_started = time.perf_counter()
            support = (
                (graph.candidate_kind == KIND_INDEX["choose_offer"])
                | (graph.candidate_kind == KIND_INDEX["place_interchange"])
                if pending
                else torch.ones_like(graph.candidate_kind, dtype=torch.bool)
            )
            batch = collate([graph])
            with torch.inference_mode():
                output = policy(batch)
                edit_probs, duration_probs = distributions(
                    policy, batch, support, output=output
                )
                action = int(
                    torch.multinomial(edit_probs.exp(), 1, generator=generator)
                )
                duration = int(
                    torch.multinomial(
                        duration_probs[action].exp(), 1, generator=generator
                    )
                )
                value = float(output["value"][0])
            policy_s += time.perf_counter() - policy_started
            steps.append(
                Decision(
                    graph,
                    support,
                    action,
                    duration,
                    float(edit_probs[action] + duration_probs[action, duration]),
                )
            )
            before_deliveries = env.lib.csim_deliveries(env.world)
            before_ms = env.lib.csim_time_ms(env.world)
            edit = graph.candidates[action]
            _obs, _reward, _done, info = env.step(
                graph_action(graph, edit), observe=False
            )
            held = bool(env.lib.csim_week_pending(env.world))
            if not info["action_ok"]:
                rejected += 1
                streak, wait = 0, DEFAULT_TURN_MS
            else:
                wait = gap_ms(duration)
                if edit.kind == "wait" and wait == 0:
                    wait = DEFAULT_TURN_MS
                streak = streak + 1 if wait == 0 else 0
                if streak >= MAX_ACTIONS_PER_TURN and not held:
                    streak, wait = 0, DEFAULT_TURN_MS
            if held:
                wait = 0
            if wait > 0:
                budget = carry + min(wait, max_ms - before_ms)
                coast_started = time.perf_counter()
                carry, step_index, _status = env.coast(budget, step_index)
                coast_s += time.perf_counter() - coast_started
                if env.lib.csim_game_over(env.world):
                    carry = 0
            if on_transition is not None:
                on_transition(
                    steps[-1],
                    value,
                    env.lib.csim_deliveries(env.world) - before_deliveries,
                    env.lib.csim_time_ms(env.world) - before_ms,
                    env.observe()["structured"],
                )
        terminal = bool(env.lib.csim_game_over(env.world))
        reason = (
            "game_over"
            if terminal
            else "decision_cap"
            if len(steps) >= max_decisions
            else "time_cap"
        )
        episode = Episode(
            0,
            sampling_seed,
            steps,
            env.lib.csim_deliveries(env.world),
            env.lib.csim_time_ms(env.world),
            terminal,
            reason,
            rejected,
        )
        if on_transition is not None and not terminal:
            episode.bootstrap_graph = env.graph()
        return episode, {
            "graph_s": graph_s,
            "policy_s": policy_s,
            "coast_s": coast_s,
        }
    finally:
        env.close()


def fresh_hand(map_seed, sampling_seed):
    """Cadence and random state for one city. Kept by a worker across updates."""

    generator = torch.Generator().manual_seed(int(sampling_seed))
    return {
        "map_seed": int(map_seed),
        "sampling_seed": int(sampling_seed),
        "generator_state": generator.get_state(),
        "streak": 0,
        "carry": 0,
        "step_index": 0,
    }


def advance(policy, env, hand, max_ms, limit, on_transition=None):
    """Play up to ``limit`` more decisions. Does not close ``env``.

    A city still alive at ``limit`` ends with termination ``horizon`` so the
    caller can keep it. Game over and the time budget end the city.
    ``hand`` is the dict ``fresh_hand`` returns, updated in place.
    """

    if limit < 1:
        raise ValueError(f"limit {limit!r} must be a positive number of decisions")
    generator = torch.Generator()
    generator.set_state(hand["generator_state"])
    steps = []
    rejected = 0
    streak = hand["streak"]
    carry = hand["carry"]
    step_index = hand["step_index"]
    rewards, values, elapsed = [], [], []
    while (
        not env.lib.csim_game_over(env.world)
        and max_ms - env.lib.csim_time_ms(env.world) >= 17
        and len(steps) < limit
    ):
        pending = bool(env.lib.csim_week_pending(env.world))
        graph = env.graph()
        support = (
            (graph.candidate_kind == KIND_INDEX["choose_offer"])
            | (graph.candidate_kind == KIND_INDEX["place_interchange"])
            if pending
            else torch.ones_like(graph.candidate_kind, dtype=torch.bool)
        )
        batch = collate([graph])
        with torch.inference_mode():
            output = policy(batch)
            edit_probs, duration_probs = distributions(
                policy, batch, support, output=output
            )
            action = int(torch.multinomial(edit_probs.exp(), 1, generator=generator))
            duration = int(
                torch.multinomial(duration_probs[action].exp(), 1, generator=generator)
            )
            value = float(output["value"][0])
        steps.append(
            Decision(
                graph,
                support,
                action,
                duration,
                float(edit_probs[action] + duration_probs[action, duration]),
            )
        )
        before_deliveries = env.lib.csim_deliveries(env.world)
        before_ms = env.lib.csim_time_ms(env.world)
        edit = graph.candidates[action]
        _obs, _reward, _done, info = env.step(graph_action(graph, edit), observe=False)
        held = bool(env.lib.csim_week_pending(env.world))
        if not info["action_ok"]:
            rejected += 1
            streak, wait = 0, DEFAULT_TURN_MS
        else:
            wait = gap_ms(duration)
            if edit.kind == "wait" and wait == 0:
                wait = DEFAULT_TURN_MS
            streak = streak + 1 if wait == 0 else 0
            if streak >= MAX_ACTIONS_PER_TURN and not held:
                streak, wait = 0, DEFAULT_TURN_MS
        if held:
            wait = 0
        if wait > 0:
            budget = carry + min(wait, max_ms - before_ms)
            carry, step_index, _status = env.coast(budget, step_index)
            if env.lib.csim_game_over(env.world):
                carry = 0
        reward = env.lib.csim_deliveries(env.world) - before_deliveries
        rewards.append(reward)
        values.append(value)
        elapsed.append(env.lib.csim_time_ms(env.world) - before_ms)
        if on_transition is not None:
            on_transition(
                steps[-1], value, reward, elapsed[-1], env.observe()["structured"]
            )
    terminal = bool(env.lib.csim_game_over(env.world))
    reason = (
        "game_over" if terminal else "horizon" if len(steps) >= limit else "time_cap"
    )
    episode = Episode(
        hand["map_seed"],
        hand["sampling_seed"],
        steps,
        sum(rewards),
        env.lib.csim_time_ms(env.world),
        terminal,
        reason,
        rejected,
    )
    if not terminal:
        episode.bootstrap_graph = env.graph()
    if not terminal and reason == "horizon":
        hand["streak"] = streak
        hand["carry"] = carry
        hand["step_index"] = step_index
        hand["generator_state"] = generator.get_state()
    return episode, rewards, values, elapsed


def sampled_episode(
    policy,
    seed,
    sampling_seed,
    preset,
    *,
    max_ms,
    max_decisions,
    on_transition=None,
    record_path=None,
):
    """Reset one map and play it. ``seed`` is the map; ``sampling_seed`` is the policy."""

    env = open_env(preset)
    env.reset(seed)
    episode, _split = play(
        policy, env, sampling_seed, max_ms, max_decisions, on_transition
    )
    episode.seed = seed
    if record_path is not None:
        write_summary(
            record_path,
            {
                "simulator": "csim",
                "format": "csim-summary-v1",
                **episode.summary(),
            },
        )
    return episode


def play_greedy(policy, seed, preset, max_ms):
    """Greedy evaluation on the C game, with the same guards as ``play_game``."""

    env = open_env(preset)
    env.reset(seed)
    rank = policy_ranker(policy)
    result = GameResult(seed=seed)
    streak = still = 0
    carry = 0
    step_index = 0
    try:
        last_ms = env.lib.csim_time_ms(env.world)
        while (
            not env.lib.csim_game_over(env.world)
            and env.lib.csim_time_ms(env.world) < max_ms
        ):
            now = env.lib.csim_time_ms(env.world)
            still = still + 1 if now == last_ms else 0
            last_ms = now
            if still >= STALL_DECISIONS:
                result.stalled = True
                break
            result.decisions += 1
            graph = env.graph()
            order, gap_for = rank(graph)
            pending = bool(env.lib.csim_week_pending(env.world))
            if pending and streak >= MAX_ACTIONS_PER_TURN:
                order = [i for i in order if graph.candidates[i].kind in SHOP_KINDS]
            accepted = None
            tries = 0
            for index in order[:MAX_TRIES]:
                tries += 1
                edit = graph.candidates[index]
                info = env.step(graph_action(graph, edit), observe=False)[3]
                if info["action_ok"]:
                    accepted = index
                    break
            result.rejected += tries - (accepted is not None)
            if accepted is None:
                result.forced_waits += 1
                streak = 0
                carry, step_index = _coast(
                    env, DEFAULT_TURN_MS, step_index, carry, max_ms
                )
                continue
            kind = graph.candidates[accepted].kind
            result.edits += 1
            result.edits_by_kind[kind] = result.edits_by_kind.get(kind, 0) + 1
            wait = gap_for(accepted)
            if kind == "wait":
                wait = wait or DEFAULT_TURN_MS
            streak = streak + 1 if wait == 0 else 0
            held = bool(env.lib.csim_week_pending(env.world))
            if streak >= MAX_ACTIONS_PER_TURN and not held:
                result.forced_waits += 1
                streak = 0
                wait = DEFAULT_TURN_MS
            if wait > 0:
                if held:
                    streak = MAX_ACTIONS_PER_TURN
                else:
                    carry, step_index = _coast(env, wait, step_index, carry, max_ms)
        result.deliveries = env.lib.csim_deliveries(env.world)
        result.time_ms = env.lib.csim_time_ms(env.world)
        result.game_over = bool(env.lib.csim_game_over(env.world))
        return result
    finally:
        env.close()


def write_summary(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")


def _coast(env, wait, step_index, carry, max_ms):
    if wait <= 0:
        return carry, step_index
    if env.lib.csim_week_pending(env.world):
        return 0, step_index
    budget = carry + min(wait, max_ms - env.lib.csim_time_ms(env.world))
    carry, step_index, _status = env.coast(budget, step_index)
    if env.lib.csim_game_over(env.world):
        carry = 0
    return carry, step_index
