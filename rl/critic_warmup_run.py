"""Collect frozen-actor games and fit the value head until the probe plateaus."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import pickle
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

from rl.critic_warmup import (
    fit_value,
    freeze_actor,
    plateau_reached,
    validate_warmup_seeds,
    value_probe,
)
from rl.ppo import write_checkpoint
from rl.runtime_digest import runtime_digest
from rl.tracking import log_metrics, log_summary


def _cycle(seeds, round_index, count):
    start = ((round_index - 1) * count) % len(seeds)
    return [seeds[(start + offset) % len(seeds)] for offset in range(count)]


def _actor_mismatch(current, initial):
    mismatched = [
        key
        for key, value in initial.items()
        if not key.startswith("value.") and not torch.equal(value, current[key])
    ]
    return mismatched


def train_run(checkpoint, out, fit_seeds, probe_seeds, config):
    from rl.ppo_rollout import rollout_job
    from rl.training import load_policy

    config.validate()
    validate_warmup_seeds(
        fit_seeds, probe_seeds, games_per_round=config.games_per_round
    )
    if out.exists():
        raise ValueError(
            f"output {out} already exists; choose a fresh folder so runs cannot mix"
        )
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    root = Path(__file__).resolve().parents[1]

    source_digest = runtime_digest(root)
    initial_bytes = Path(checkpoint).read_bytes()
    out.mkdir(parents=True)
    snapshot = out / "source.pt"
    snapshot.write_bytes(initial_bytes)
    policy, meta = load_policy(snapshot)
    base = torch.load(snapshot, map_location="cpu", weights_only=True)
    initial_state = copy_state(policy)
    freeze_actor(policy)
    optimiser = torch.optim.AdamW(
        policy.value.parameters(), lr=config.learning_rate, weight_decay=0
    )
    (out / "records").mkdir()
    manifest = {
        "algorithm": "critic-warmup-v1",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True
            ).strip()
        ),
        "runtime_sha256": source_digest,
        "config": asdict(config),
        "initial_checkpoint": str(Path(checkpoint).resolve()),
        "initial_sha256": hashlib.sha256(initial_bytes).hexdigest(),
        "rules_preset": meta["rules_preset"],
        "fit_seeds": list(fit_seeds),
        "probe_seeds": list(probe_seeds),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "stop_rule": (
            "two consecutive fresh probes each fail to raise explained variance by "
            f"{config.ev_margin} or to cut value loss by {config.loss_margin:.0%}"
        ),
        "phase": "initializing",
    }

    def status(phase, **fields):
        manifest.update(phase=phase, **fields)
        pending = out / "run.pending"
        pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        pending.replace(out / "run.json")
        print(phase, fields, flush=True)

    write_checkpoint(out / "initial.pt", policy, base, config, {"round": 0})
    history = []
    best_ev = None
    best_round = 0
    reason = "max_rounds"
    try:
        with multiprocessing.get_context("spawn").Pool(config.workers) as pool:
            with (out / "metrics.jsonl").open("w") as stream:
                for round_index in range(1, config.max_rounds + 1):
                    if runtime_digest(root) != source_digest:
                        raise RuntimeError(
                            "Policy/game source changed during the warm-up; preserve the artifacts and start a fresh run after review"
                        )
                    fit_maps = _cycle(fit_seeds, round_index, config.games_per_round)
                    fitted = _collect_and_fit(
                        pool,
                        policy,
                        optimiser,
                        config,
                        out,
                        base,
                        round_index,
                        fit_maps,
                        initial_state,
                        rollout_job,
                    )
                    probe_maps = _cycle(
                        probe_seeds, round_index, config.games_per_round
                    )
                    probe = _collect(
                        pool,
                        out / "last.pt",
                        probe_maps,
                        config,
                        out,
                        f"probe{round_index}",
                        rollout_job,
                        sample_base=config.seed
                        + 50_000
                        + (round_index - 1) * config.games_per_round,
                    )
                    scored = value_probe(probe, config)
                    history.append(scored)
                    if scored["explained_variance"] is not None and (
                        best_ev is None or scored["explained_variance"] > best_ev
                    ):
                        best_ev = scored["explained_variance"]
                        best_round = round_index
                        write_checkpoint(
                            out / "best.pt",
                            policy,
                            base,
                            config,
                            {"round": round_index, "probe": scored},
                        )
                    metrics = {
                        "round": round_index,
                        "fit_seeds": fit_maps,
                        "probe_seeds": probe_maps,
                        "fit": fitted,
                        "probe": scored,
                        "plateau": plateau_reached(
                            history,
                            patience=config.patience,
                            ev_margin=config.ev_margin,
                            loss_margin=config.loss_margin,
                        ),
                    }
                    line = json.dumps(metrics, allow_nan=False)
                    stream.write(line + "\n")
                    stream.flush()
                    log_metrics(metrics, round_index)
                    status("probe_complete", **metrics)
                    if metrics["plateau"]:
                        reason = "plateau"
                        break
        if not (out / "best.pt").exists():
            write_checkpoint(
                out / "best.pt", policy, base, config, {"round": best_round}
            )
        manifest["best_round"] = best_round
        manifest["best_explained_variance"] = best_ev
        manifest["stop_reason"] = reason
        status(
            "complete",
            stop_reason=reason,
            best_round=best_round,
            best_explained_variance=best_ev,
            rounds=len(history),
        )
        log_summary(
            {
                "selection": {
                    "stop_reason": reason,
                    "best_round": best_round,
                    "best_explained_variance": best_ev
                    if best_ev is not None
                    else float("nan"),
                    "rounds": len(history),
                }
            }
        )
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise
    return manifest


def copy_state(policy):
    return {key: value.detach().clone() for key, value in policy.state_dict().items()}


def _collect(pool, checkpoint, maps, config, out, label, rollout_job, *, sample_base):
    jobs = [
        (
            str(checkpoint),
            seed,
            sample_base + index,
            config.max_ms,
            config.max_decisions,
            str(out / "records" / f"{label}-seed{seed}-member{index}.json"),
            config.simulator,
        )
        for index, seed in enumerate(maps)
    ]
    episodes = [pickle.loads(payload) for payload in pool.map(rollout_job, jobs)]
    (out / f"{label}.json").write_text(
        json.dumps([episode.summary() for episode in episodes], indent=2) + "\n"
    )
    return episodes


def _collect_and_fit(
    pool,
    policy,
    optimiser,
    config,
    out,
    base,
    round_index,
    maps,
    initial_state,
    rollout_job,
):
    checkpoint = out / f"old-{round_index:03d}.pt"
    write_checkpoint(checkpoint, policy, base, config, {"round": round_index - 1})
    episodes = _collect(
        pool,
        checkpoint,
        maps,
        config,
        out,
        f"fit{round_index}",
        rollout_job,
        sample_base=config.seed + (round_index - 1) * config.games_per_round,
    )
    mismatched = _actor_mismatch(policy.state_dict(), initial_state)
    if mismatched:
        raise RuntimeError(
            f"warm-up actor parameters changed before round {round_index}: {mismatched[:8]}. Discard this run; the value fit must leave the Sol BC actor unchanged"
        )
    fitted = fit_value(policy, episodes, optimiser, config)
    mismatched = _actor_mismatch(policy.state_dict(), initial_state)
    if mismatched:
        raise RuntimeError(
            f"warm-up actor parameters changed during round {round_index}: {mismatched[:8]}. Discard this run; only policy.value may change"
        )
    write_checkpoint(
        out / "last.pt", policy, base, config, {"round": round_index, "fit": fitted}
    )
    return fitted
