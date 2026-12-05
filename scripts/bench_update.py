"""Time one GRPO update (a sampled group plus the learning step) and save its records.

The group is the live trainer's: ``--games`` sampled games of one checkpoint on one
training map, played in a spawn pool of ``--workers`` processes, then the clipped GRPO
step against a frozen copy of that checkpoint. The default collates every decision once.
``--no-whole-group-batch`` prepares chunks of 16 while later games still run
(``PreparedGroup``), as ``train_grpo.py --no-whole-group-batch`` does. The script prints the rollout and learning
wall times and writes ``outcome.json`` (deliveries, decisions, sampled actions and their
log-likelihoods, no timings) plus one game record per member under ``--out``, so two
source trees can be compared by diffing those files.

    SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy pixi run -e train python \
        scripts/bench_update.py output/edit-policy/sol-bc-run1/best.pt \
        --out output/perf/bench-new
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

import rl  # noqa: E402,F401  (puts src/ on sys.path)
from rl.grpo_rollout import load_csim, rollout_job  # noqa: E402
from rl.grpo_training import (  # noqa: E402
    GRPOConfig,
    PreparedGroup,
    update_policy,
)
from rl.learning import prepare_learner, resolve_device  # noqa: E402
from rl.training import load_policy  # noqa: E402


def timed_rollout_job(job):
    """``rollout_job`` plus the worker's CPU seconds, which load from other
    processes on the machine barely changes (wall time does)."""

    start = time.process_time()
    split = None
    if len(job) > 6 and job[6] == "csim":
        checkpoint, seed, sampling_seed, horizon, decisions, record, _ = job
        torch.set_num_threads(1)
        policy, metadata = load_policy(Path(checkpoint))
        player = load_csim()
        env = player.open_env(metadata["rules_preset"])
        env.reset(seed)
        episode, split = player.play(policy, env, sampling_seed, horizon, decisions)
        episode.seed = seed
        player.write_summary(
            record,
            {"simulator": "csim", "format": "csim-summary-v1", **episode.summary()},
        )
        payload = pickle.dumps(episode, protocol=5)
    else:
        payload = rollout_job(job)
    return payload, time.process_time() - start, split


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map-seed", type=int, default=300)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--whole-group-batch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Collate every decision in the group once per epoch. "
            "--no-whole-group-batch scores chunks of 16 while later games run."
        ),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--csim",
        action="store_true",
        help="Benchmark the C simulator and report per-game graph, policy and coast times.",
    )
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument("--max-decisions", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.map_seed % 10 >= 8:
        parser.error(
            f"--map-seed {args.map_seed} is a validation or test map (last digit "
            f"{args.map_seed % 10}); pick a training map whose last digit is 0-7"
        )
    if args.out.exists():
        parser.error(f"--out {args.out} already exists; choose a fresh folder")
    checkpoint = args.checkpoint.resolve()
    config = GRPOConfig(
        max_ms=int(args.max_minutes * 60_000),
        group_size=args.games,
        device=args.device,
        whole_group_batch=args.whole_group_batch,
        epochs=args.epochs,
    )
    device = resolve_device(args.device)
    config.validate()
    records = args.out / "records"
    records.mkdir(parents=True)
    jobs = [
        (
            str(checkpoint),
            args.map_seed,
            args.sampling_seed + member,
            config.max_ms,
            args.max_decisions,
            str(records / f"member{member}.json"),
            "csim" if args.csim else "python",
        )
        for member in range(args.games)
    ]
    torch.set_num_threads(1)
    policy, _ = load_policy(checkpoint)
    reference = copy.deepcopy(policy).eval().requires_grad_(False)
    optimiser = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=config.learning_rate
    )
    prepare_learner(policy, reference, optimiser, device)
    group = (
        None
        if config.whole_group_batch
        else PreparedGroup(reference, config, len(jobs))
    )
    collected = []
    game_cpu_s = []
    game_splits = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        # Pay the spawn and import cost before the clock starts, as the trainer does.
        list(pool.map(abs, range(args.workers)))
        start = time.perf_counter()
        # As the trainer does, prepare learning batches while later games run.
        for payload, cpu, split in pool.map(timed_rollout_job, jobs):
            episode = pickle.loads(payload)
            collected.append(episode)
            if group is not None:
                group.add(episode)
            game_cpu_s.append(round(cpu, 2))
            if split is not None:
                game_splits.append(split)
        rollout_s = time.perf_counter() - start
    episodes = collected
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    metrics = update_policy(
        policy, reference, episodes, optimiser, config, prepared=group
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    learn_s = time.perf_counter() - start
    outcome = {
        "map_seed": args.map_seed,
        "games": [
            {
                **episode.summary(),
                "actions": [[s.action, s.duration] for s in episode.steps],
                "log_probs": [s.old_log_prob for s in episode.steps],
            }
            for episode in episodes
        ],
        "loss": metrics["loss"],
        "kl": metrics["kl"],
    }
    (args.out / "outcome.json").write_text(json.dumps(outcome, indent=1) + "\n")
    timing = {
        "learning_device": str(device),
        "whole_group_batch": config.whole_group_batch,
        "epochs": config.epochs,
        "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        "rollout_s": round(rollout_s, 2),
        "learn_s": round(learn_s, 2),
        "update_s": round(rollout_s + learn_s, 2),
        "game_cpu_s": game_cpu_s,
        "deliveries": [g["deliveries"] for g in outcome["games"]],
        "decisions": [len(g["actions"]) for g in outcome["games"]],
        "sim_s": [round(e.time_ms / 1000) for e in episodes],
    }
    if game_splits:
        timing["game_splits"] = game_splits
    (args.out / "timing.json").write_text(json.dumps(timing) + "\n")
    print(json.dumps(timing), flush=True)
    return timing


if __name__ == "__main__":
    main()
