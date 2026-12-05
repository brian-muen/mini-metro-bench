"""Kaiming-uniform EditPolicy for a PPO run that loads no checkpoint."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from rl.model import EditPolicy
from rl.training import CHECKPOINT_FORMAT, TrainConfig

INIT_NAME = "kaiming-uniform"
_KAIMING_A = math.sqrt(5)


def kaiming_uniform_policy(hidden: int = 64, layers: int = 3) -> EditPolicy:
    """A new actor. Linear and embedding weights are Kaiming uniform.

    ``a`` is sqrt(5), which is what ``nn.Linear.reset_parameters`` uses.
    Linear biases use that layer's ``1/sqrt(fan_in)`` uniform bound.
    LayerNorm stays at scale one and bias zero.
    """

    policy = EditPolicy(hidden=hidden, layers=layers)
    for module in policy.modules():
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=_KAIMING_A)
            bound = module.weight.shape[1] ** -0.5
            nn.init.uniform_(module.bias, -bound, bound)
        elif isinstance(module, nn.Embedding):
            nn.init.kaiming_uniform_(module.weight, a=_KAIMING_A)
    return policy


def scratch_rules_preset(simulator: str) -> str:
    if simulator == "csim":
        # The experts' and the 128-seed benchmark's rules (a new line comes with a train).
        return "mini-metro-env"
    if simulator == "python":
        from rules_presets import CURRENT_RULES_PRESET

        return CURRENT_RULES_PRESET
    raise ValueError(
        f"simulator {simulator!r} is not python or csim. "
        "python records the current Python preset; csim records mm-current-12."
    )


def write_kaiming_checkpoint(path: Path, *, rules_preset: str, seed: int) -> None:
    if not isinstance(rules_preset, str) or not rules_preset:
        raise ValueError(
            f"rules_preset {rules_preset!r} must be a non-empty preset name"
        )
    if type(seed) is not int:
        raise ValueError(
            f"seed {seed!r} must be an int so the Kaiming draw is reproducible"
        )
    torch.manual_seed(seed)
    policy = kaiming_uniform_policy()
    payload = {
        "format": CHECKPOINT_FORMAT,
        "state_dict": policy.state_dict(),
        "config": json.dumps(asdict(TrainConfig())),
        "rules_preset": rules_preset,
        "corpus_digest": INIT_NAME,
        "metrics": json.dumps({"initialization": INIT_NAME}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)
