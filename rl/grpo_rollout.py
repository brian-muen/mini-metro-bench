"""Stochastic joint edit/duration proposals for outcome-supervised GRPO.

One proposal is sampled and attempted per decision. A rejection advances time;
we never substitute a different edit and then attribute its reward to the sampled
one. Cadence guards are deterministic environment responses to raw proposals.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import torch

from env import MiniMetroEnv
from harness.game import DEFAULT_TURN_MS, TurnClock, advance_turn
from harness.prompt import MAX_ACTIONS_PER_TURN
from harness.records.recorder import RecordingEnv
from rl.edit_actions import edit_action
from rl.graph import SHOP_KINDS, EditGraph, build_graph
from rl.grpo import distributions
from rl.model import collate
from rl.play import gap_ms


@dataclass
class Decision:
    graph: EditGraph
    support: torch.Tensor
    action: int
    duration: int
    old_log_prob: float


@dataclass
class Episode:
    seed: int
    sampling_seed: int
    steps: list[Decision]
    deliveries: int
    time_ms: int
    game_over: bool
    termination: str
    rejected: int
    # Set by the C player when a truncated game still needs V(s'). Not pickled onward.
    bootstrap_graph: object = None

    def summary(self):
        return {
            key: getattr(self, key)
            for key in (
                "seed",
                "sampling_seed",
                "deliveries",
                "time_ms",
                "game_over",
                "termination",
                "rejected",
            )
        } | {"decisions": len(self.steps)}


def proposal_support(candidates, *, pending):
    return torch.tensor(
        [not pending or edit.kind in SHOP_KINDS for edit in candidates],
        dtype=torch.bool,
    )


@torch.no_grad()
def load_csim():
    """Import the C game player. Spawned workers do not have ``csim/`` on the path."""

    import sys

    folder = str(Path(__file__).resolve().parents[1] / "csim")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import csim_rollout

    return csim_rollout


def rollout(
    policy,
    seed,
    sampling_seed,
    preset,
    *,
    max_ms,
    max_decisions,
    record_path=None,
    on_transition=None,
    simulator="python",
):
    if simulator == "csim":
        policy.eval()
        return load_csim().sampled_episode(
            policy,
            seed,
            sampling_seed,
            preset,
            max_ms=max_ms,
            max_decisions=max_decisions,
            on_transition=on_transition,
            record_path=record_path,
        )
    if simulator != "python":
        raise ValueError(
            f"simulator {simulator!r} is not python or csim. "
            "python is MiniMetroEnv; csim plays the same decisions on the C game."
        )
    policy.eval()
    generator = torch.Generator().manual_seed(sampling_seed)
    env = RecordingEnv(
        MiniMetroEnv(rules_preset=preset),
        meta={
            "driver": "grpo:sampled-proposals",
            "sampling_seed": sampling_seed,
        },
    )
    env.reset(seed=seed)
    clock, steps, streak, rejected = TurnClock(), [], 0, 0
    while (
        not env.mediator.is_game_over
        and max_ms - env.mediator.time_ms >= 17
        and len(steps) < max_decisions
    ):
        state = env.observe()["structured"]
        graph = build_graph(state)
        support = proposal_support(
            graph.candidates, pending=env.mediator.is_week_boundary_pending
        )
        batch = collate([graph])
        output = policy(batch)
        edit_probs, duration_probs = distributions(
            policy, batch, support, output=output
        )
        before_deliveries, before_ms = env.mediator.deliveries, env.mediator.time_ms
        action = int(torch.multinomial(edit_probs.exp(), 1, generator=generator))
        duration = int(
            torch.multinomial(duration_probs[action].exp(), 1, generator=generator)
        )
        steps.append(
            Decision(
                graph,
                support,
                action,
                duration,
                float(edit_probs[action] + duration_probs[action, duration]),
            )
        )
        edit = graph.candidates[action]
        _, _, _, info = env.step(edit_action(edit, state))
        if not info["action_ok"]:
            rejected += 1
            streak, wait = 0, DEFAULT_TURN_MS
        else:
            wait = gap_ms(duration)
            if edit.kind == "wait" and wait == 0:
                wait = DEFAULT_TURN_MS
            streak = streak + 1 if wait == 0 else 0
            if (
                streak >= MAX_ACTIONS_PER_TURN
                and not env.mediator.is_week_boundary_pending
            ):
                streak, wait = 0, DEFAULT_TURN_MS
        if wait > 0:
            advance_turn(env, min(wait, max_ms - env.mediator.time_ms), clock)
        if on_transition is not None:
            on_transition(
                steps[-1],
                float(output["value"][0]),
                env.mediator.deliveries - before_deliveries,
                env.mediator.time_ms - before_ms,
                env.observe()["structured"],
            )
    terminal = env.mediator.is_game_over
    reason = (
        "game_over"
        if terminal
        else "decision_cap"
        if len(steps) >= max_decisions
        else "time_cap"
    )
    if record_path is not None:
        Path(record_path).parent.mkdir(parents=True, exist_ok=True)
        env.save(Path(record_path))
    return Episode(
        seed,
        sampling_seed,
        steps,
        env.mediator.deliveries,
        env.mediator.time_ms,
        terminal,
        reason,
        rejected,
    )


def rollout_job(job):
    """Spawn-safe worker: immutable old checkpoint and independent sampler seed."""
    from rl.training import load_policy

    checkpoint, seed, sample_seed, horizon, decisions, record, *rest = job
    simulator = rest[0] if rest else "python"
    torch.set_num_threads(1)
    policy, metadata = load_policy(Path(checkpoint))
    episode = rollout(
        policy,
        seed,
        sample_seed,
        metadata["rules_preset"],
        max_ms=horizon,
        max_decisions=decisions,
        record_path=record,
        simulator=simulator,
    )

    # Plain bytes avoid thousands of shared-memory tensor file descriptors.
    # This payload is consumed only from our own local worker, never from files.
    return pickle.dumps(episode, protocol=5)
