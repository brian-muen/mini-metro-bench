"""Potential-based danger shaping for PPO (docs/reward-shaping.pdf, section 4).

Phi(s) = -min(c * sum_i (timer_i / limit)^2 + c' * |stations on no line|, cap)

and every game-over state gets Phi = -cap, so dying never looks like relief.
The shaping term gamma^(dt/u) Phi(s') - Phi(s) is added to the per-decision
delivery reward when computing advantages only; the critic keeps learning the
unshaped delivery return, so the shaping acts as a prior V + Phi on the
critic and cannot change the optimal policy.

Phi is read from the graph station features that rl/graph.py already builds:
column 3 is overcrowding_ms / limit_ms, column 6 is 1 when no line serves the
station.
"""

from __future__ import annotations

import math

TIMER_COLUMN = 3
UNCONNECTED_COLUMN = 6


def danger(stations, timer_coef, unconnected_coef):
    """Unclipped danger of one state, from its graph's station feature rows."""

    if stations.ndim != 2 or stations.shape[1] <= UNCONNECTED_COLUMN:
        raise ValueError(
            f"station features of shape {tuple(stations.shape)} lack the timer and "
            "on-no-line columns that shaping reads"
        )
    timers = stations[:, TIMER_COLUMN].clamp(0.0, 1.0)
    unconnected = stations[:, UNCONNECTED_COLUMN]
    return float(timer_coef * (timers * timers).sum() + unconnected_coef * unconnected.sum())


def potential(stations, config, n_lines=0):
    phi = -min(
        danger(stations, config.shaping_timer_coef, config.shaping_unconnected_coef),
        config.shaping_cap,
    )
    # Line potential: shaping_line_coef deliveries per line in use, up to
    # shaping_line_cap lines. Potential-based, so a create/remove cycle nets 0.
    line_coef = getattr(config, "shaping_line_coef", 0.0)
    if line_coef > 0:
        phi += line_coef * min(n_lines, getattr(config, "shaping_line_cap", 6))
    return phi


def shaping_terms(trajectory, config):
    """Per-decision gamma^(dt/u) Phi(s_{t+1}) - Phi(s_t), in delivery units."""

    steps = trajectory.episode.steps
    phis = [potential(step.graph.stations, config, step.graph.lines.shape[0]) for step in steps]
    if trajectory.episode.game_over:
        end = -config.shaping_cap
    else:
        end_stations = getattr(trajectory, "end_stations", None)
        if end_stations is None:
            raise ValueError(
                "a cut trajectory has no end-state station features; shaping needs "
                "them to close the potential. Recollect with this rollout code."
            )
        end = potential(end_stations, config, getattr(trajectory, "end_lines", 0))
    nexts = phis[1:] + [end]
    terms = []
    for phi, nxt, dt in zip(phis, nexts, trajectory.elapsed_ms):
        discount = config.gamma ** (dt / config.discount_unit_ms)
        term = discount * nxt - phi
        if not math.isfinite(term):
            raise ValueError(f"shaping term {term} is not finite")
        terms.append(term)
    return terms
