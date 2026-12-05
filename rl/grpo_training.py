"""Critic-free, episode-balanced updates and a bounded GRPO training run."""

from __future__ import annotations

import json
import math
import operator
from dataclasses import asdict, dataclass

import torch

from rl.grpo import (
    clipped_surrogate,
    distributions,
    group_advantages,
    joint_kl,
    selected_log_prob,
    trajectory_weights,
)
from rl.grpo_rollout import rollout_job
from rl.model import collate
from rl.on_policy_run import evaluate_checkpoint as evaluate_checkpoint


@dataclass(frozen=True)
class GRPOConfig:
    updates: int = 8
    group_size: int = 4
    epochs: int = 2
    learning_rate: float = 1e-4
    clip: float = 0.2
    beta: float = 0.02
    batch_size: int = 16
    max_ms: int = 1_200_000
    validation_max_ms: int = 3_600_000
    max_decisions: int = 2000
    seed: int = 0
    eval_every: int = 2
    workers: int = 4
    device: str = "cpu"
    whole_group_batch: bool = False

    def validate(self):
        if type(self.whole_group_batch) is not bool:
            raise ValueError(
                f"whole_group_batch={self.whole_group_batch!r} must be boolean"
            )
        if not isinstance(self.device, str) or self.device.split(":")[0] not in (
            "cpu",
            "cuda",
        ):
            raise ValueError(f"device={self.device!r} must be cpu or cuda[:index]")
        for key in (
            "updates",
            "group_size",
            "epochs",
            "batch_size",
            "max_ms",
            "validation_max_ms",
            "max_decisions",
            "eval_every",
            "workers",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key}={value!r} must be a positive integer")
        if self.group_size < 2:
            raise ValueError(
                f"group_size={self.group_size} needs at least two games on the same map seed"
            )
        if (
            min(self.max_ms, self.validation_max_ms) < 17
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError(
                f"max_ms={self.max_ms}, validation_max_ms={self.validation_max_ms}, seed={self.seed}: allow at least 17 ms and a nonnegative sampler seed"
            )
        for key in ("learning_rate", "clip", "beta"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0 or (key != "beta" and value == 0):
                raise ValueError(
                    f"{key}={value!r} must be finite and {'nonnegative' if key == 'beta' else 'positive'}"
                )
        if self.clip >= 1:
            raise ValueError(f"clip={self.clip} must lie between 0 and 1")


def _plain(model):
    """No forward hooks and no per-instance ``forward`` anywhere in ``model``:
    nothing attached to it can observe a call or change a batch."""

    from torch.nn.modules import module as torch_module

    if torch_module._global_forward_hooks or torch_module._global_forward_pre_hooks:
        return False
    return not any(
        module._forward_hooks or module._forward_pre_hooks or "forward" in vars(module)
        for module in model.modules()
    )


def _reusable(reference):
    """Whether a reference forward can be run once and reused: plain, eval mode
    and no gradients."""

    return (
        _plain(reference)
        and not any(module.training for module in reference.modules())
        and not any(parameter.requires_grad for parameter in reference.parameters())
    )


def _bytes(tensor):
    return tensor.detach().reshape(-1).contiguous().view(torch.uint8)


def _tensors(reference):
    return [*reference.named_parameters(), *reference.named_buffers()]


def _layout(tensor):
    return tensor.dtype, tensor.shape, tensor.stride()


def _weights(reference):
    """Each named parameter and buffer with its layout and a copy of its bytes
    (an edit through ``.data`` leaves the version counter alone)."""

    return [
        (name, tensor, _layout(tensor), _bytes(tensor).clone())
        for name, tensor in _tensors(reference)
    ]


def _same_weights(saved, reference):
    """Same names, tensor objects, layouts and bytes (bitwise: -0.0 is not 0.0)."""

    current = _tensors(reference)
    return len(saved) == len(current) and all(
        name == other_name
        and tensor is other
        and layout == _layout(other)
        and torch.equal(saved_bytes, _bytes(other))
        for (name, tensor, layout, saved_bytes), (other_name, other) in zip(
            saved, current
        )
    )


def _batch(reference, chunk):
    """One learning batch: its tensors and the frozen reference's distributions."""

    device = next(reference.parameters()).device
    batch = collate([s.graph for s in chunk]).to(device)
    support = torch.cat([s.support for s in chunk]).to(device)
    actions = torch.tensor([s.action for s in chunk], device=device)
    durations = torch.tensor([s.duration for s in chunk], device=device)
    with torch.no_grad():
        reference_output = distributions(reference, batch, support)
    return batch, support, actions, durations, reference_output


class PreparedGroup:
    """The reward-independent part of ``update_policy``, done while games arrive.

    ``update_policy`` cuts batches of ``config.batch_size`` steps from the
    group's games in order, so a batch is ready once every game up to its last
    step has arrived. ``add`` collates each ready batch and runs the frozen
    reference on it, exactly as ``update_policy`` would, but only when the
    reference is already frozen and plain (``_reusable``), so nothing here
    changes it or can tell. A batch that raises is left for ``update_policy`` to
    redo, so its error comes where it always did. Passing the group to
    ``update_policy`` also lets it reuse each batch and reference output in
    later epochs. Batches made before the reference's weights changed are
    dropped, as are all of them if either model gains a hook or an instance
    ``forward``. Opting in asserts what those checks cannot see: the models'
    ``forward`` methods are pure functions of their weights and inputs that do
    not change those inputs, and the games' steps do not change between
    ``add`` and the update.
    """

    def __init__(self, reference, config, group_size):
        self.reference = reference
        self.batch_size = config.batch_size
        self.group_size = group_size
        self.episodes = []
        self.batches = {}
        self._steps = []
        self._weights = _weights(reference)

    def add(self, episode):
        if len(self.episodes) == self.group_size:
            raise ValueError(
                f"this group already has its {self.group_size} games; start a new PreparedGroup for the next update"
            )
        self.episodes.append(episode)
        self._steps.extend(episode.steps)
        if not _reusable(self.reference):
            return
        if not _same_weights(self._weights, self.reference):
            self.batches.clear()
            self._weights = _weights(self.reference)
        complete = len(self.episodes) == self.group_size
        for start in range(0, len(self._steps), self.batch_size):
            stop = start + self.batch_size
            if start in self.batches:
                continue
            if stop > len(self._steps) and not complete:
                break
            try:
                self.batches[start] = _batch(self.reference, self._steps[start:stop])
            except Exception:
                continue


def update_policy(
    policy, reference, episodes, optimiser, config, *, update=1, prepared=None
):
    """One GRPO update. ``prepared`` is a ``PreparedGroup`` fed exactly these
    ``episodes`` (in order) for this ``reference``; its batches are used as is,
    and batches are reused across epochs (see ``PreparedGroup``)."""

    if type(update) is not int or update < 1:
        raise ValueError(
            f"update={update!r} must be a positive integer; GRPO does not use it for a schedule"
        )
    if len(episodes) < 2 or len({e.seed for e in episodes}) != 1:
        raise ValueError("a GRPO group needs at least two games from the same map seed")
    if policy is reference:
        raise ValueError(
            "reference must be a distinct frozen BC policy, not the trainable actor"
        )
    if any(not e.steps for e in episodes):
        raise ValueError(
            "a rollout has no decisions; increase its horizon/decision budget"
        )
    if prepared is not None and config.whole_group_batch:
        raise ValueError(
            "whole_group_batch=True cannot reuse chunked PreparedGroup batches; pass prepared=None"
        )
    if prepared is not None:
        if (
            prepared.reference is not reference
            or prepared.batch_size != config.batch_size
            or len(prepared.episodes) != len(episodes)
            or not all(map(operator.is_, prepared.episodes, episodes))
        ):
            raise ValueError(
                "prepared batches belong to another group, reference or batch size; "
                "feed a fresh PreparedGroup exactly this update's games in order"
            )
    device = next(policy.parameters()).device
    reference.to(device)
    policy.train()
    reference.eval().requires_grad_(False)
    reuse = (
        prepared is not None
        and _reusable(reference)
        and _plain(policy)
        and _same_weights(prepared._weights, reference)
    )
    batches = dict(prepared.batches) if reuse else {}
    for parameter in policy.value.parameters():
        parameter.requires_grad_(False)
    rewards = [e.deliveries for e in episodes]
    advantage = group_advantages(rewards)
    lengths = [len(e.steps) for e in episodes]
    steps = [s for e in episodes for s in e.steps]
    weights = trajectory_weights(lengths).to(device)
    advantages = torch.repeat_interleave(advantage, torch.tensor(lengths)).to(device)
    old = torch.tensor([s.old_log_prob for s in steps], device=device)
    batch_size = len(steps) if config.whole_group_batch else config.batch_size
    if config.whole_group_batch and _reusable(reference) and _plain(policy):
        batches[0] = _batch(reference, steps)
    initial_error = 0.0
    for epoch in range(config.epochs):
        optimiser.zero_grad()
        totals = {"loss": 0.0, "kl": 0.0, "clip_fraction": 0.0}
        for start in range(0, len(steps), batch_size):
            chunk = steps[start : start + batch_size]
            stop = start + len(chunk)
            prepared_batch = batches.get(start)
            if prepared_batch is None:
                batch = collate([s.graph for s in chunk]).to(device)
                support = torch.cat([s.support for s in chunk]).to(device)
                actions = torch.tensor([s.action for s in chunk], device=device)
                durations = torch.tensor([s.duration for s in chunk], device=device)
                reference_output = None
            else:
                batch, support, actions, durations, reference_output = prepared_batch
            edit, gap = distributions(policy, batch, support)
            logp = selected_log_prob(edit, gap, batch, actions, durations)
            if epoch == 0:
                initial_error = max(
                    initial_error, float((logp.detach() - old[start:stop]).abs().max())
                )
            if epoch == 0 and initial_error > 1e-3:
                raise RuntimeError(
                    f"stored rollout likelihood differs from the old actor by {initial_error}; discard this group and restore the exact sampling checkpoint"
                )
            if reference_output is None:
                with torch.no_grad():
                    reference_output = distributions(reference, batch, support)
                if reuse:
                    # Frozen, plain reference, same inputs: the next epoch reuses it.
                    batches[start] = (
                        batch,
                        support,
                        actions,
                        durations,
                        reference_output,
                    )
            ref_edit, ref_gap = reference_output
            kl = joint_kl(edit, gap, ref_edit, ref_gap, batch)
            surrogate, clipped = clipped_surrogate(
                logp, old[start:stop], advantages[start:stop], config.clip
            )
            loss = ((surrogate + config.beta * kl) * weights[start:stop]).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite GRPO loss on map seed {episodes[0].seed}; lower the learning rate and inspect the saved rollout"
                )
            loss.backward()
            totals["loss"] += float(loss.detach())
            totals["kl"] += float((kl.detach() * weights[start:stop]).sum())
            totals["clip_fraction"] += float(
                (clipped.float() * weights[start:stop]).sum()
            )
        norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1.0, error_if_nonfinite=True
        )
        optimiser.step()
    return {
        **totals,
        "gradient_norm": float(norm),
        "initial_ratio_error": initial_error,
        "reward_mean": sum(rewards) / len(rewards),
        "reward_std": float(
            torch.tensor(rewards, dtype=torch.float32).std(unbiased=False)
        ),
        "rewards": rewards,
        "decisions": len(steps),
        "terminal_games": sum(e.game_over for e in episodes),
    }


def write_checkpoint(path, policy, base, config, metrics):
    payload = {
        **base,
        "state_dict": policy.state_dict(),
        "metrics": json.dumps(metrics, allow_nan=False),
        "grpo": json.dumps(asdict(config)),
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
    accept_source_change=False,
    simulator="python",
):
    from rl.on_policy_run import train_run as run

    return run(
        checkpoint,
        out,
        training_seeds,
        validation_seeds,
        config,
        algorithm="grpo-outcome-graph-v1",
        rollout_job=rollout_job,
        update_policy=update_policy,
        write_checkpoint=write_checkpoint,
        use_reference=True,
        resume=resume,
        optimizer_resume=True,
        accept_source_change=accept_source_change,
        prepare_group=None if config.whole_group_batch else PreparedGroup,
        simulator=simulator,
    )


# Kept for existing local comparison callers.
