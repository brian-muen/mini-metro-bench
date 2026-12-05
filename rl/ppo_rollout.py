"""PPO delivery/value ledger on the same sampled control path as GRPO."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import torch

from rl.graph import build_graph
from rl.grpo_rollout import Episode, rollout
from rl.model import collate


@dataclass
class Trajectory:
    episode: Episode
    rewards: list[float]
    values: list[float]
    elapsed_ms: list[int]
    bootstrap_value: float
    # Station feature rows of the state after the last decision of a cut
    # (not game-over) trajectory, for potential-based shaping.
    end_stations: object = None
    end_lines: int = 0

    def summary(self):
        return self.episode.summary() | {
            "reward_sum": sum(self.rewards),
            "bootstrap_value": self.bootstrap_value,
        }


@torch.no_grad()
def collect(
    policy,
    seed,
    sampling_seed,
    preset,
    *,
    max_ms,
    max_decisions,
    record_path=None,
    simulator="python",
):
    rewards, values, elapsed, final = [], [], [], []

    def transition(decision, value, reward, dt, state):
        rewards.append(float(reward))
        values.append(value)
        elapsed.append(dt)
        final[:] = [state]

    episode = rollout(
        policy,
        seed,
        sampling_seed,
        preset,
        max_ms=max_ms,
        max_decisions=max_decisions,
        record_path=record_path,
        on_transition=transition,
        simulator=simulator,
    )
    bootstrap = 0.0
    end_stations = None
    end_lines = 0
    if not episode.game_over and final:
        graph = episode.bootstrap_graph
        if graph is None:
            graph = build_graph(final[0])
        bootstrap = float(policy(collate([graph]))["value"][0])
        end_stations = graph.stations
        end_lines = int(graph.lines.shape[0])
        episode.bootstrap_graph = None
    if sum(rewards) != episode.deliveries:
        raise RuntimeError(
            f"PPO reward ledger {sum(rewards)} differs from {episode.deliveries} deliveries on seed {seed}; discard the rollout and inspect simulator reward accounting"
        )
    return Trajectory(episode, rewards, values, elapsed, bootstrap, end_stations, end_lines)


def rollout_job(job):
    from rl.training import load_policy

    checkpoint, seed, sample_seed, horizon, decisions, record, *rest = job
    simulator = rest[0] if rest else "python"
    torch.set_num_threads(1)
    policy, meta = load_policy(Path(checkpoint))
    result = collect(
        policy,
        seed,
        sample_seed,
        meta["rules_preset"],
        max_ms=horizon,
        max_decisions=decisions,
        record_path=record,
        simulator=simulator,
    )
    from rl.packed_steps import PackedSteps

    result.episode.steps = PackedSteps(result.episode.steps)
    return pickle.dumps(result, protocol=5)
