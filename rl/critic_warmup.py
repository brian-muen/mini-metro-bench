"""Fit the edit policy's value head while the Sol BC actor stays fixed.

The stop is a fresh-probe plateau, not a literal zero value loss. Zheng et al.,
Secrets of RLHF Part I, arXiv:2307.04964, Section 5.3.3, pre-train the critic
before policy updates. Map-to-map delivery totals still differ, so explained
variance and value loss level off above zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from rl.model import collate
from rl.ppo import gae

EXCLUDED_BASELINE_SEEDS = frozenset(range(300, 308))


@dataclass(frozen=True)
class WarmupConfig:
    games_per_round: int = 4
    max_rounds: int = 12
    epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 1e-4
    max_grad_norm: float = 0.5
    patience: int = 2
    ev_margin: float = 0.01
    loss_margin: float = 0.01
    gamma: float = 1.0
    gae_lambda: float = 0.95
    discount_unit_ms: int = 5000
    reward_scale: float = 0.01
    max_ms: int = 1_200_000
    max_decisions: int = 2000
    seed: int = 0
    workers: int = 4
    simulator: str = "python"

    def validate(self):
        for key in (
            "games_per_round",
            "max_rounds",
            "epochs",
            "batch_size",
            "discount_unit_ms",
            "max_ms",
            "max_decisions",
            "patience",
            "workers",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key}={value!r} must be a positive integer")
        if self.simulator not in ("python", "csim"):
            raise ValueError(f"simulator={self.simulator!r} must be python or csim")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError(f"seed={self.seed!r} must be a nonnegative integer")
        for key in (
            "learning_rate",
            "max_grad_norm",
            "ev_margin",
            "loss_margin",
            "gamma",
            "gae_lambda",
            "reward_scale",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}={value!r} must be finite and nonnegative")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError(
                f"gamma={self.gamma}, gae_lambda={self.gae_lambda}: require gamma in (0,1] and lambda in [0,1]"
            )
        if min(self.learning_rate, self.reward_scale, self.max_grad_norm) <= 0:
            raise ValueError(
                "warm-up learning_rate, reward_scale and max_grad_norm must be positive"
            )
        if self.max_ms < 17:
            raise ValueError(
                "warm-up horizon must allow at least 17 ms; increase max duration"
            )
        if not 0 < self.ev_margin < 1 or not 0 < self.loss_margin < 1:
            raise ValueError(
                f"ev_margin={self.ev_margin}, loss_margin={self.loss_margin}: require both in (0,1)"
            )


def validate_warmup_seeds(fit_seeds, probe_seeds, *, games_per_round):
    """Training groups 0–7 only, disjoint, and off the PPO baseline maps 300–307."""

    def check(name, seeds):
        if (
            not seeds
            or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)
        ):
            raise ValueError(
                f"{name} seeds {seeds!r} must be distinct nonnegative integers"
            )
        held = [seed for seed in seeds if seed % 10 >= 8]
        if held:
            group = held[0] % 10
            raise ValueError(
                f"{name} seed {held[0]} is in group {group}; warm-up uses training groups 0-7 only, leaving group 8 for validation and group 9 for test"
            )
        banned = [seed for seed in seeds if seed in EXCLUDED_BASELINE_SEEDS]
        if banned:
            raise ValueError(
                f"{name} seed {banned[0]} is one of the PPO baseline maps 300-307; choose another group 0-7 seed"
            )
        if games_per_round > len(seeds):
            raise ValueError(
                f"{name} has {len(seeds)} seeds but a round plays {games_per_round}; provide at least one seed per game"
            )

    check("fit", fit_seeds)
    check("probe", probe_seeds)
    shared = sorted(set(fit_seeds) & set(probe_seeds))
    if shared:
        raise ValueError(
            f"fit and probe seeds must be disjoint; {shared[0]} is in both. A probe has to be a map the fit did not just train on"
        )


def freeze_actor(policy):
    """Train `policy.value` only. Every other parameter stays at the BC checkpoint."""

    policy.requires_grad_(False)
    policy.value.requires_grad_(True)
    hot = [
        name
        for name, parameter in policy.named_parameters()
        if parameter.requires_grad and not name.startswith("value.")
    ]
    if hot:
        raise ValueError(
            f"critic warm-up found trainable actor parameters {hot}; freeze every parameter except policy.value"
        )
    if not any(parameter.requires_grad for parameter in policy.value.parameters()):
        raise ValueError(
            "critic warm-up requires policy.value to be trainable; it is fully frozen"
        )


def _targets(trajectories, config):
    if not trajectories or any(
        not trajectory.episode.steps for trajectory in trajectories
    ):
        raise ValueError(
            "critic warm-up needs nonempty trajectories; increase rollout time or the decision budget"
        )
    targets, values = [], []
    for trajectory in trajectories:
        lengths = (
            len(trajectory.episode.steps),
            len(trajectory.rewards),
            len(trajectory.values),
            len(trajectory.elapsed_ms),
        )
        if len(set(lengths)) != 1:
            raise ValueError(
                f"warm-up transition ledger lengths {lengths} (decisions/rewards/values/elapsed) differ; discard incomplete trajectories and recollect"
            )
        _, returns = gae(
            [reward * config.reward_scale for reward in trajectory.rewards],
            trajectory.values,
            trajectory.bootstrap_value,
            trajectory.episode.game_over,
            trajectory.elapsed_ms,
            gamma=config.gamma,
            lam=config.gae_lambda,
            unit_ms=config.discount_unit_ms,
        )
        targets.append(returns)
        values.extend(trajectory.values)
    target = torch.cat(targets).detach()
    stored = torch.tensor(values, dtype=torch.float32)
    if not torch.isfinite(torch.cat([target, stored])).all():
        raise ValueError(
            "warm-up values and GAE returns must be finite; discard invalid trajectories"
        )
    return target, stored


def value_probe(trajectories, config):
    """Score the values stored at collection against GAE returns. No parameter update."""

    target, stored = _targets(trajectories, config)
    loss = 0.5 * (stored - target).square().mean()
    variance = target.var(unbiased=False)
    explained = (
        None
        if float(variance) < 1e-8
        else float(1 - (target - stored).var(unbiased=False) / variance)
    )
    deliveries = [trajectory.episode.deliveries for trajectory in trajectories]
    return {
        "value_loss": float(loss),
        "explained_variance": explained,
        "decisions": int(target.shape[0]),
        "reward_mean": sum(deliveries) / len(deliveries),
    }


def probe_improved(previous, current, *, ev_margin, loss_margin):
    previous_ev = previous["explained_variance"]
    current_ev = current["explained_variance"]
    ev_up = (
        previous_ev is not None
        and current_ev is not None
        and current_ev >= previous_ev + ev_margin
    )
    previous_loss = previous["value_loss"]
    loss_down = previous_loss > 0 and current["value_loss"] <= previous_loss * (
        1 - loss_margin
    )
    return ev_up or loss_down


def plateau_reached(history, *, patience=2, ev_margin=0.01, loss_margin=0.01):
    """True when the last `patience` probes each failed to beat the probe before them."""

    if len(history) < patience + 1:
        return False
    tail = history[-(patience + 1) :]
    return all(
        not probe_improved(
            tail[index], tail[index + 1], ev_margin=ev_margin, loss_margin=loss_margin
        )
        for index in range(patience)
    )


def _forward_values(policy, steps):
    return policy(collate([step.graph for step in steps]))["value"]


def fit_value(policy, trajectories, optimiser, config):
    """Regress `policy.value` to detached GAE returns. The actor gets no gradient."""

    freeze_actor(policy)
    config.validate()
    steps = [step for trajectory in trajectories for step in trajectory.episode.steps]
    target, stored = _targets(trajectories, config)
    policy.eval()
    with torch.no_grad():
        predicted = _forward_values(policy, steps)
        if not torch.isfinite(predicted).all():
            raise RuntimeError(
                "warm-up checkpoint produces non-finite values; restore finite weights and recollect trajectories"
            )
        initial_error = float((predicted - stored).abs().max())
    if initial_error > 1e-3:
        raise RuntimeError(
            f"warm-up stored values differ from the current head by {initial_error}; recollect with this checkpoint before fitting"
        )
    policy.train()
    count = 0
    total_loss = 0.0
    total_norm = 0.0
    for _epoch in range(config.epochs):
        order = torch.randperm(len(steps))
        for indices in order.split(config.batch_size):
            chosen = [steps[index] for index in indices.tolist()]
            predicted = _forward_values(policy, chosen)
            loss = 0.5 * (predicted - target[indices]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "warm-up value loss became non-finite; lower the learning rate and inspect delivery targets"
                )
            optimiser.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                policy.value.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            optimiser.step()
            count += 1
            total_loss += float(loss.detach())
            total_norm += float(norm)
    policy.eval()
    return {
        "value_loss": total_loss / max(count, 1),
        "optimizer_steps": count,
        "gradient_norm": total_norm / max(count, 1),
        "initial_value_error": initial_error,
        "decisions": len(steps),
    }
