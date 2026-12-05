"""Outcome-supervised GRPO for joint graph-edit and duration proposals.

DeepSeekMath §4.1.2 / Eq. 3: https://arxiv.org/html/2402.03300v3
A map seed is a prompt, a sampled game is an output, and deliveries are its
outcome reward. We use exact categorical KL for the small discrete action space
instead of the paper's sampled KL estimator. No value model is used.
"""

from __future__ import annotations

import torch

from rl.model import log_softmax_per_graph


def group_advantages(rewards):
    if len(rewards) < 2:
        raise ValueError(
            f"group has {len(rewards)} games; supply at least two on the same map seed"
        )
    values = torch.as_tensor(rewards, dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError(f"group rewards {rewards!r} must all be finite deliveries")
    std = values.std(unbiased=False)
    return (values - values.mean()) / std.clamp(min=1e-8)


def distributions(policy, batch, support, *, output=None):
    """Edit log-probs and per-edit conditional duration log-probs."""
    if support.shape != batch.candidate_kind.shape or support.dtype != torch.bool:
        raise ValueError(
            "candidate support must be one boolean per enumerated candidate"
        )
    counts = torch.zeros(
        batch.graphs, dtype=torch.long, device=batch.candidate_kind.device
    ).index_add_(0, batch.candidate_graph, support.long())
    if (counts == 0).any():
        raise ValueError(
            "a graph has no supported proposal; supply at least one legal structural choice"
        )
    if output is None:
        output = policy(batch)
    logits = output["logits"].masked_fill(~support, -torch.inf)
    edit = log_softmax_per_graph(logits, batch.candidate_graph, batch.graphs)
    indices = torch.arange(len(logits), device=logits.device)
    gap = policy.gap_logits(output, batch, indices).log_softmax(-1)
    return edit, gap


def selected_log_prob(edit, gap, batch, actions, durations):
    selected = batch.candidate_offset + actions
    return edit[selected] + gap[selected, durations]


def joint_kl(edit, gap, reference_edit, reference_gap, batch):
    """Exact KL(new joint edit/duration || frozen BC joint), per graph."""
    support = torch.isfinite(edit)
    if not torch.equal(support, torch.isfinite(reference_edit)):
        raise ValueError(
            "current/reference candidate support differs; recompute both on the same stored mask"
        )
    safe_edit = edit.masked_fill(~support, 0)
    safe_reference = reference_edit.masked_fill(~support, 0)
    gap_kl = (gap.exp() * (gap - reference_gap)).sum(-1)
    terms = edit.exp() * (safe_edit - safe_reference + gap_kl)
    return (
        terms.new_zeros(batch.graphs)
        .index_add_(0, batch.candidate_graph, terms)
        .clamp(min=0)
    )


def clipped_surrogate(log_prob, old_log_prob, advantage, clip):
    ratio = (log_prob - old_log_prob).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * advantage, clipped * advantage)
    return loss, (ratio - 1).abs() > clip


def trajectory_weights(lengths):
    if not lengths or min(lengths) < 1:
        raise ValueError(
            f"trajectory lengths {lengths!r} must be positive and nonempty"
        )
    return torch.cat(
        [torch.full((length,), 1 / (len(lengths) * length)) for length in lengths]
    )
