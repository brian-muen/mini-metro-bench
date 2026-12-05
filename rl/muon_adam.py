"""Muon for linear weights, AdamW for embeddings, biases and LayerNorm.

PyTorch's Muon orthogonalizes a matrix momentum with Newton–Schulz. With
``adjust_lr_fn="match_rms_adamw"`` the step is multiplied by
``0.2 * sqrt(max(rows, cols))``, which is how that implementation reuses an
AdamW learning rate (``torch.optim.Muon`` in the installed PyTorch 2.13).
Weight decay stays 0.

Update ``u`` of a run of ``updates`` uses
``base * (1 + cos(pi * (u - 1) / updates)) / 2``. That is the cosine schedule
in ``CosineAnnealingLR`` with ``T_max`` equal to the run length and
``eta_min`` 0. A saved AdamW state is resumed as AdamW and is not decayed.
"""

from __future__ import annotations

import math

import torch
from torch import nn

FORMAT = "muon-adam-v1"


class MuonAdam:
    """One step API over Muon matrix weights and an AdamW group."""

    def __init__(self, policy, learning_rate, weight_decay=0.0):
        # weight_decay is decoupled and applies to the Muon (matrix) group only;
        # PPO passes 0. BC (TrainConfig.optimizer="muon") passes its weight decay.
        muon_params, adam_params = _split(policy)
        self.muon = torch.optim.Muon(
            muon_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
        self.adamw = torch.optim.AdamW(adam_params, lr=learning_rate, weight_decay=0)
        self.param_groups = [*self.muon.param_groups, *self.adamw.param_groups]

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        if closure is not None:
            raise ValueError(
                "MuonAdam.step does not take a closure; backward the loss, then step"
            )
        self.muon.step()
        self.adamw.step()

    @property
    def state(self):
        merged = {}
        merged.update(self.muon.state)
        merged.update(self.adamw.state)
        return merged

    def state_dict(self):
        return {
            "format": FORMAT,
            "muon": self.muon.state_dict(),
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state):
        if state.get("format") != FORMAT or "muon" not in state or "adamw" not in state:
            raise ValueError(
                f"optimizer state format {state.get('format')!r} is not {FORMAT}. "
                "A Muon resume needs both the Muon and AdamW moments."
            )
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])
        self.param_groups = [*self.muon.param_groups, *self.adamw.param_groups]


def build_optimizer(policy, learning_rate, saved=None):
    """Build the new-run optimizer, or reload a Muon or AdamW resume state."""

    if saved is None or (isinstance(saved, dict) and saved.get("format") == FORMAT):
        optimizer = MuonAdam(policy, learning_rate)
        if saved is not None:
            optimizer.load_state_dict(saved)
        return optimizer
    if isinstance(saved, dict) and "state" in saved and "param_groups" in saved:
        optimizer = torch.optim.AdamW(
            policy.parameters(), lr=learning_rate, weight_decay=0
        )
        try:
            optimizer.load_state_dict(saved)
        except (ValueError, RuntimeError) as error:
            raise ValueError(
                f"saved Adam moments do not match this policy ({error}). "
                "Start a fresh run."
            ) from error
        return optimizer
    found = saved.get("format") if isinstance(saved, dict) else type(saved).__name__
    raise ValueError(
        f"optimizer state format {found!r} is neither {FORMAT} nor AdamW. "
        "Start a fresh run."
    )


def cosine_learning_rate(base_lr, update, updates):
    """Return the cosine rate for this 1-indexed update. The last update is near 0."""

    if type(update) is not int or type(updates) is not int:
        raise ValueError(
            f"update {update!r} and updates {updates!r} must be integers so the "
            "cosine schedule has a position in the run"
        )
    if updates < 1:
        raise ValueError(
            f"updates {updates} must be positive so the cosine has a run length"
        )
    if not 1 <= update <= updates:
        raise ValueError(
            f"update {update} is outside 1..{updates}, so the cosine has no "
            "learning rate for it"
        )
    if base_lr <= 0:
        raise ValueError(
            f"learning rate {base_lr} must be positive before the cosine decays it"
        )
    progress = (update - 1) / updates
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def wsd_learning_rate(base_lr, update, updates, warmup_frac, decay_frac):
    """Warmup-stable-decay for this 1-indexed update.

    Linear warmup over the first ``warmup_frac`` of the run, the full rate
    through the middle, then linear decay to 0 over the last ``decay_frac``.
    The last update is near 0, like the cosine.
    """

    if type(update) is not int or type(updates) is not int:
        raise ValueError(
            f"update {update!r} and updates {updates!r} must be integers so the "
            "schedule has a position in the run"
        )
    if updates < 1 or not 1 <= update <= updates:
        raise ValueError(f"update {update} is outside 1..{updates}")
    if base_lr <= 0:
        raise ValueError(f"learning rate {base_lr} must be positive")
    if not (0 <= warmup_frac < 1 and 0 < decay_frac <= 1 and warmup_frac + decay_frac <= 1):
        raise ValueError(
            f"warmup_frac={warmup_frac} and decay_frac={decay_frac} must be fractions "
            "of the run with decay > 0 and warmup + decay <= 1"
        )
    warmup = round(warmup_frac * updates)
    decay = max(1, round(decay_frac * updates))
    if update <= warmup:
        return base_lr * update / warmup
    decay_start = updates - decay
    if update <= decay_start:
        return base_lr
    return base_lr * (updates - update + 1) / (decay + 1)


def set_update_learning_rate(
    optimizer,
    base_lr,
    update,
    updates,
    schedule="cosine",
    warmup_frac=0.0,
    decay_frac=0.2,
):
    """Apply the schedule to a Muon run. An AdamW resume keeps its saved rate."""

    if isinstance(optimizer, MuonAdam):
        if schedule == "wsd":
            rate = wsd_learning_rate(base_lr, update, updates, warmup_frac, decay_frac)
        elif schedule == "cosine":
            rate = cosine_learning_rate(base_lr, update, updates)
        else:
            raise ValueError(f"lr schedule {schedule!r} is not cosine or wsd")
        for group in optimizer.param_groups:
            group["lr"] = rate
        return rate
    return float(optimizer.param_groups[0]["lr"])


def _split(policy):
    embeddings = {
        id(module.weight)
        for module in policy.modules()
        if isinstance(module, nn.Embedding)
    }
    muon, adam = [], []
    for parameter in policy.parameters():
        if parameter.ndim == 2 and id(parameter) not in embeddings:
            muon.append(parameter)
        else:
            adam.append(parameter)
    if not muon:
        raise ValueError(
            f"{type(policy).__name__} has no linear matrix weights for Muon. "
            "Muon steps nn.Linear weights; embeddings, biases and LayerNorm stay on AdamW."
        )
    if not adam:
        raise ValueError(
            f"{type(policy).__name__} has no embedding, bias, or LayerNorm "
            "parameters for AdamW."
        )
    return muon, adam
