"""Clipped actor-critic PPO for structured edits and conditional durations.

PPO Eq. 7 and GAE: https://arxiv.org/pdf/1707.06347
Rewards are delivery increments; discounting optionally follows elapsed game time.
The default coefficient is 0, so an untethered run takes no frozen reference.
A positive coefficient adds Baker et al., Video PreTraining, Appendix G.1
equation (2): ρ KL(π_pt || π_θ). ρ is multiplied by reference_kl_decay after
each update. The first update uses the full coefficient.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import torch

from rl.grpo import (
    clipped_surrogate,
    distributions,
    joint_kl,
    selected_log_prob,
)
from rl.model import collate


@dataclass(frozen=True)
class PPOConfig:
    updates: int = 8
    games_per_update: int = 4
    epochs: int = 4
    learning_rate: float = 1e-4
    clip: float = 0.2
    batch_size: int = 16
    max_ms: int = 1_200_000
    validation_max_ms: int = 3_600_000
    max_decisions: int = 2000
    seed: int = 0
    eval_every: int = 2
    workers: int = 4
    device: str = "cpu"
    gamma: float = 1.0
    gae_lambda: float = 0.95
    discount_unit_ms: int = 5000
    reward_scale: float = 0.01
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    reference_kl_coef: float = 0.0
    reference_kl_decay: float = 1.0
    stale_overlap: bool = True
    decisions_per_game: int = 0
    lr_schedule: str = "cosine"
    lr_warmup_frac: float = 0.0
    lr_decay_frac: float = 0.2
    # Potential-based danger shaping (docs/reward-shaping.pdf). 0 turns it off.
    shaping_timer_coef: float = 0.0
    shaping_unconnected_coef: float = 0.0
    shaping_cap: float = 40.0
    # Line potential (rl/shaping.py): deliveries per line in use, capped. 0 = off.
    shaping_line_coef: float = 0.0
    shaping_line_cap: int = 6
    # State-only GAIL reward (rl/gail.py): coef per game second times the clipped
    # discriminator logit, actor-only. 0 = off.
    gail_coef: float = 0.0
    gail_expert: tuple = ()
    gail_hidden: int = 64
    gail_lr: float = 1e-4
    gail_steps: int = 8
    # Horizon rollouts only: probability the environment accepts an offered New Line
    # itself (unrecorded), so the policy plays states with more lines.
    force_new_line_p: float = 0.0

    @property
    def group_size(self):
        return self.games_per_update

    @property
    def shaping_on(self):
        return (
            self.shaping_timer_coef > 0
            or self.shaping_unconnected_coef > 0
            or self.shaping_line_coef > 0
        )

    def validate(self):
        if not isinstance(self.device, str) or self.device.split(":")[0] not in (
            "cpu",
            "cuda",
        ):
            raise ValueError(f"device={self.device!r} must be cpu or cuda[:index]")
        for key in (
            "updates",
            "games_per_update",
            "epochs",
            "batch_size",
            "max_ms",
            "validation_max_ms",
            "max_decisions",
            "eval_every",
            "workers",
            "discount_unit_ms",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key}={value!r} must be a positive integer")
        if min(self.max_ms, self.validation_max_ms) < 17:
            raise ValueError(
                "PPO horizons must allow at least 17 ms; increase max/validation duration"
            )
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError(f"seed={self.seed!r} must be a nonnegative integer")
        for key in (
            "learning_rate",
            "clip",
            "gamma",
            "gae_lambda",
            "reward_scale",
            "value_coef",
            "entropy_coef",
            "max_grad_norm",
            "target_kl",
            "reference_kl_coef",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}={value!r} must be finite and nonnegative")
        if (
            not 0 < self.clip < 1
            or not 0 < self.gamma <= 1
            or not 0 <= self.gae_lambda <= 1
        ):
            raise ValueError(
                f"clip={self.clip}, gamma={self.gamma}, gae_lambda={self.gae_lambda}: require clip in (0,1), gamma in (0,1], lambda in [0,1]"
            )
        if min(self.learning_rate, self.reward_scale, self.max_grad_norm) <= 0:
            raise ValueError(
                "PPO learning_rate, reward_scale and max_grad_norm must be positive"
            )
        decay = self.reference_kl_decay
        if (
            type(decay) not in (int, float)
            or not math.isfinite(decay)
            or not 0 < decay <= 1
        ):
            raise ValueError(
                f"reference_kl_decay={decay!r} must be finite and in (0, 1]; "
                "1 keeps the coefficient fixed and 0.9995 multiplies it after each update"
            )
        if type(self.decisions_per_game) is not int or self.decisions_per_game < 0:
            raise ValueError(
                f"decisions_per_game={self.decisions_per_game!r} must be 0 or a positive integer. "
                "0 plays each city until it dies. A positive count cuts a living city there "
                "and continues it on the next update."
            )
        if self.lr_schedule not in ("cosine", "wsd"):
            raise ValueError(f"lr_schedule={self.lr_schedule!r} must be cosine or wsd")
        if not (
            0 <= self.lr_warmup_frac < 1
            and 0 < self.lr_decay_frac <= 1
            and self.lr_warmup_frac + self.lr_decay_frac <= 1
        ):
            raise ValueError(
                f"lr_warmup_frac={self.lr_warmup_frac} and lr_decay_frac={self.lr_decay_frac} "
                "must satisfy 0 <= warmup, 0 < decay, warmup + decay <= 1"
            )
        for key in ("shaping_timer_coef", "shaping_unconnected_coef", "shaping_cap"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}={value!r} must be finite and nonnegative")
        if self.gail_coef > 0 and not self.gail_expert:
            raise ValueError("gail_coef > 0 needs gail_expert corpus folders")
        if self.shaping_on and self.shaping_cap <= 0:
            raise ValueError("shaping_cap must be positive when shaping is on")
        if self.decisions_per_game and self.workers != self.games_per_update:
            raise ValueError(
                f"decisions_per_game={self.decisions_per_game} keeps one city in each worker, "
                f"but workers is {self.workers} and games_per_update is {self.games_per_update}. "
                "Set them equal, or leave decisions_per_game at 0."
            )
        if type(self.stale_overlap) is not bool:
            raise ValueError(
                f"stale_overlap={self.stale_overlap!r} must be true or false. "
                "true plays the next group during Adam on the weights from before that step; "
                "false waits until Adam finishes."
            )


def reference_kl_coefficient(config, update):
    """ρ at this update. Update 1 uses reference_kl_coef; later updates decay it."""
    if type(update) is not int or update < 1:
        raise ValueError(
            f"update={update!r} must be a positive integer; "
            "the first update uses the full reference KL coefficient"
        )
    return config.reference_kl_coef * config.reference_kl_decay ** (update - 1)


def pretrained_kl(current_edit, current_gap, reference_edit, reference_gap, batch):
    """KL(π_pt || π_θ) over the joint edit and duration.

    Video PreTraining Appendix G.1 writes L_klpt = ρ KL(π_pt, π_θ). That comma
    order is the expectation under the frozen pretrained policy.
    """
    return joint_kl(reference_edit, reference_gap, current_edit, current_gap, batch)


def assert_reference_actor(policy, reference):
    left = policy.state_dict()
    right = reference.state_dict()
    actor = [key for key in left if not key.startswith("value.")]
    missing = [key for key in actor if key not in right]
    extra = [key for key in right if not key.startswith("value.") and key not in left]
    differ = [
        key for key in actor if key in right and not torch.equal(left[key], right[key])
    ]
    bad = missing + extra + differ
    if bad:
        shown = ", ".join(bad[:6])
        raise ValueError(
            f"training actor and frozen reference differ on {shown}. "
            "The tether starts from a warmed critic whose non-value weights match "
            "the reference (Sol BC). Pass that pair, or omit the reference KL."
        )


def gae(
    rewards,
    values,
    bootstrap,
    terminal,
    elapsed_ms,
    *,
    gamma=1.0,
    lam=0.95,
    unit_ms=5000,
):
    if not rewards or len(rewards) != len(values) or len(rewards) != len(elapsed_ms):
        raise ValueError(
            "PPO rewards, values and elapsed_ms must have the same nonzero length"
        )
    if not 0 < gamma <= 1 or not 0 <= lam <= 1 or unit_ms <= 0:
        raise ValueError(
            f"gamma={gamma}, lambda={lam}, unit_ms={unit_ms}: require gamma in (0,1], lambda in [0,1] and positive time unit"
        )
    if (
        not all(math.isfinite(v) for v in [*rewards, *values, bootstrap, *elapsed_ms])
        or min(elapsed_ms) < 0
    ):
        raise ValueError(
            "PPO rewards/values/bootstrap must be finite and elapsed times finite and nonnegative"
        )
    result = torch.empty(len(rewards), dtype=torch.float32)
    carry = 0.0
    for i in reversed(range(len(rewards))):
        discount = gamma ** (elapsed_ms[i] / unit_ms)
        if i == len(rewards) - 1:
            next_value = 0.0 if terminal else bootstrap
            if terminal:
                discount = 0.0
        else:
            next_value = values[i + 1]
        delta = rewards[i] + discount * next_value - values[i]
        carry = delta + discount * lam * carry
        result[i] = carry
    return result, result + torch.tensor(values, dtype=torch.float32)


def _terms(policy, steps, batch=None, support=None):
    """Pass ``batch``/``support`` from an earlier call on the same steps to skip re-collating."""
    device = next(policy.parameters()).device
    if batch is None:
        batch = collate([s.graph for s in steps]).to(device, non_blocking=True)
    if support is None:
        support = torch.cat([s.support for s in steps]).to(device, non_blocking=True)
    output = policy(batch)
    edit, gap = distributions(policy, batch, support, output=output)
    logp = selected_log_prob(
        edit,
        gap,
        batch,
        torch.tensor([s.action for s in steps], device=device),
        torch.tensor([s.duration for s in steps], device=device),
    )
    safe_edit = edit.masked_fill(~torch.isfinite(edit), 0)
    conditional_entropy = -(gap.exp() * gap).sum(-1)
    entropy = edit.exp() * (conditional_entropy - safe_edit)
    entropy = entropy.new_zeros(batch.graphs).index_add_(
        0, batch.candidate_graph, entropy
    )
    return logp, output["value"], entropy, edit, gap, batch, support


def update_policy(policy, reference, trajectories, optimiser, config, *, update=1):
    config.validate()
    device = next(policy.parameters()).device
    if reference is not None:
        reference.to(device)
    coefficient = reference_kl_coefficient(config, update)
    if coefficient > 0 or config.reference_kl_coef > 0:
        if reference is None:
            raise ValueError(
                f"PPO reference KL coefficient is {config.reference_kl_coef}; "
                "pass the frozen pretrained policy. A coefficient of 0 is the "
                "untethered run and takes no reference."
            )
        if reference is policy:
            raise ValueError(
                "reference must be a distinct frozen pretrained policy, not the trainable actor"
            )
        reference.eval().requires_grad_(False)
    elif reference is not None:
        raise ValueError("PPO uses no frozen reference; pass reference=None")
    if not trajectories or any(not t.episode.steps for t in trajectories):
        raise ValueError(
            "PPO needs nonempty trajectories; increase rollout time or decision budget"
        )
    policy.train().requires_grad_(True)
    # Graphs stay on the CPU: each minibatch is collated there and moved in one copy.
    steps = [s for t in trajectories for s in t.episode.steps]
    gail = None
    if getattr(config, "gail_coef", 0.0) > 0:
        from rl.gail import discriminator

        gail = discriminator(config, device)
        gail.update([s.graph for s in steps])
    advantages, returns = [], []
    for t in trajectories:
        lengths = (
            len(t.episode.steps),
            len(t.rewards),
            len(t.values),
            len(t.elapsed_ms),
        )
        if len(set(lengths)) != 1:
            raise ValueError(
                f"PPO transition ledger lengths {lengths} (decisions/rewards/values/elapsed) differ; discard incomplete trajectories and recollect"
            )
        gae_args = dict(
            values=t.values,
            bootstrap=t.bootstrap_value,
            terminal=t.episode.game_over,
            elapsed_ms=t.elapsed_ms,
            gamma=config.gamma,
            lam=config.gae_lambda,
            unit_ms=config.discount_unit_ms,
        )
        a, r = gae([v * config.reward_scale for v in t.rewards], **gae_args)
        if config.shaping_on or gail is not None:
            # Shaped advantages for the actor; the critic keeps the unshaped return r.
            extra = [0.0] * len(t.rewards)
            if config.shaping_on:
                from rl.shaping import shaping_terms

                extra = [e + f for e, f in zip(extra, shaping_terms(t, config))]
            if gail is not None:
                extra = [e + g for e, g in zip(extra, gail.terms(t, config))]
            shaped = [(v + f) * config.reward_scale for v, f in zip(t.rewards, extra)]
            a, _ = gae(shaped, **gae_args)
        advantages.append(a)
        returns.append(r)
    advantage = torch.cat(advantages).to(device)
    target = torch.cat(returns).detach().to(device)
    old = torch.tensor([s.old_log_prob for s in steps], device=device)
    old_values = torch.tensor(
        [v for t in trajectories for v in t.values], device=device
    )
    if not torch.isfinite(torch.cat([old, old_values, target, advantage])).all():
        raise ValueError(
            "PPO rollout likelihoods, values and targets must be finite; discard invalid trajectories"
        )
    if len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / advantage.std(
            unbiased=False
        ).clamp(min=1e-8)
    count = 0
    stopped = False
    epochs = 0
    totals = {
        key: 0.0
        for key in (
            "loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
            "gradient_norm",
            "reference_kl",
        )
    }
    for epoch in range(config.epochs):
        order = torch.randperm(len(steps))
        for indices in order.split(config.batch_size):
            chosen = [steps[i] for i in indices.tolist()]
            logp, value, entropy, edit, gap, batch, support = _terms(policy, chosen)
            logratio = logp - old[indices]
            approx_kl = (torch.expm1(logratio) - logratio).mean()
            if not torch.isfinite(approx_kl):
                raise RuntimeError(
                    "PPO old-policy KL became non-finite; lower learning rate and inspect saved trajectories"
                )
            if (
                config.target_kl > 0
                and float(approx_kl.detach()) > 1.5 * config.target_kl
            ):
                stopped = True
                break
            surrogate, clipped = clipped_surrogate(
                logp, old[indices], advantage[indices], config.clip
            )
            value_loss = 0.5 * (value - target[indices]).square().mean()
            if coefficient > 0:
                with torch.no_grad():
                    *_, ref_edit, ref_gap, _, _ = _terms(
                        reference, chosen, batch=batch, support=support
                    )
                reference_kl = pretrained_kl(edit, gap, ref_edit, ref_gap, batch).mean()
            else:
                reference_kl = logp.new_zeros(())
            loss = (
                surrogate.mean()
                + config.value_coef * value_loss
                - config.entropy_coef * entropy.mean()
                + coefficient * reference_kl
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "PPO loss became non-finite; lower learning rate and inspect delivery/value targets"
                )
            optimiser.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            optimiser.step()
            count += 1
            metrics = {
                "loss": loss,
                "policy_loss": surrogate.mean(),
                "value_loss": value_loss,
                "entropy": entropy.mean(),
                "approx_kl": approx_kl,
                "clip_fraction": clipped.float().mean(),
                "gradient_norm": norm,
                "reference_kl": reference_kl,
            }
            for key, value in metrics.items():
                totals[key] += float(value.detach())
        if stopped:
            break
        epochs = epoch + 1
    rewards = [t.episode.deliveries for t in trajectories]
    variance = target.var(unbiased=False)
    explained = (
        None
        if variance < 1e-8
        else float(1 - (target - old_values).var(unbiased=False) / variance)
    )
    return {
        **{k: v / max(count, 1) for k, v in totals.items()},
        "reference_kl_coef": coefficient,
        **(gail.last if gail is not None else {}),
        "optimizer_steps": count,
        "epochs_completed": epochs,
        "epochs_started": epoch + 1,
        "early_stopped": stopped,
        "explained_variance": explained,
        "reward_mean": sum(rewards) / len(rewards),
        "reward_std": float(
            torch.tensor(rewards, dtype=torch.float32).std(unbiased=False)
        ),
        "rewards": rewards,
        "decisions": len(steps),
        "terminal_games": sum(t.episode.game_over for t in trajectories),
    }


def write_checkpoint(path, policy, base, config, metrics):
    payload = {
        **base,
        "state_dict": policy.state_dict(),
        "metrics": json.dumps(metrics, allow_nan=False),
        "ppo": json.dumps(asdict(config)),
    }
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def train_run(
    checkpoint,
    out,
    training_seeds,
    validation_seeds,
    config,
    *,
    resume=False,
    reference_checkpoint=None,
    accept_source_change=False,
    simulator="python",
    from_scratch=False,
):
    from rl.on_policy_run import train_run as run
    from rl.ppo_rollout import rollout_job

    if from_scratch and (
        reference_checkpoint is not None or config.reference_kl_coef > 0
    ):
        raise ValueError(
            "a from-scratch policy has no behaviour-cloning actor to tether. "
            "Leave reference_kl_coef at 0 and omit reference_checkpoint, "
            "or start from a behaviour-cloning checkpoint."
        )
    if config.reference_kl_coef > 0 and reference_checkpoint is None and not resume:
        raise ValueError(
            f"PPO reference KL coefficient is {config.reference_kl_coef}; "
            "pass reference_checkpoint, the frozen pretrained policy. "
            "A coefficient of 0 is the untethered run."
        )
    if config.reference_kl_coef == 0 and reference_checkpoint is not None:
        raise ValueError(
            "reference_checkpoint was set but reference_kl_coef is 0, so the "
            "frozen policy would not enter the loss. Set the coefficient or omit the reference."
        )
    if resume and reference_checkpoint is not None:
        raise ValueError(
            "resume reloads reference.pt from the run folder. Omit reference_checkpoint "
            "and repeat reference_kl_coef and reference_kl_decay."
        )
    return run(
        checkpoint,
        out,
        training_seeds,
        validation_seeds,
        config,
        algorithm="ppo-gae-graph-v1",
        rollout_job=rollout_job,
        update_policy=update_policy,
        write_checkpoint=write_checkpoint,
        use_reference=False,
        resume=resume,
        optimizer_resume=True,
        reference_checkpoint=reference_checkpoint,
        accept_source_change=accept_source_change,
        simulator=simulator,
        from_scratch=from_scratch,
    )
