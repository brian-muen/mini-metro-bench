"""Explicit learner-device selection; rollout workers keep CPU checkpoints."""

from __future__ import annotations

import os

import torch


def resolve_device(name):
    try:
        device = torch.device(name)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            f"learning device {name!r} is invalid; use cpu or cuda[:index]"
        ) from error
    if device.type not in ("cpu", "cuda"):
        raise ValueError(
            f"learning device {name!r} is unsupported; use cpu or cuda[:index]"
        )
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"learning device {name!r} requested CUDA, but CUDA is not available; install CUDA-enabled PyTorch on the 5070 machine or use --device cpu"
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(
                f"learning device {name!r} has no GPU; available device indices are 0..{torch.cuda.device_count() - 1}"
            )
    return device


def prepare_learner(policy, reference, optimizer, device):
    """Move weights and resumed optimizer moments together, retaining FP32 master weights."""
    if device.type == "cuda":
        setting = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if setting not in (":4096:8", ":16:8"):
            raise ValueError(
                f"CUBLAS_WORKSPACE_CONFIG={setting!r} cannot provide deterministic CUDA learning; set :4096:8 or :16:8 before starting the trainer"
            )
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    policy.to(device)
    if reference is not None:
        reference.to(device)
    for state in optimizer.state.values():
        for key, value in state.items():
            # Non-capturable Adam deliberately keeps its scalar step on the CPU.
            if torch.is_tensor(value) and key != "step":
                state[key] = value.to(device)
