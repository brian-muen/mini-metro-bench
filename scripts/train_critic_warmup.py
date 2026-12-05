"""Fit the Sol BC value head with the actor frozen, and stop on a fresh-probe plateau.

Example: python scripts/train_critic_warmup.py output/edit-policy/sol-bc-run1/best.pt
         --out output/edit-policy/sol-critic-warmup1 --workers 4
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import rl  # noqa: E402,F401
from rl.tracking import add_tracking_args, tracking  # noqa: E402

DEFAULT_FIT_SEEDS = [310, 311, 312, 313, 314, 315, 316, 317]
DEFAULT_PROBE_SEEDS = [320, 321, 322, 323, 324, 325, 326, 327]


def main(argv=None):
    parser = argparse_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_minutes) or args.max_minutes <= 0:
        parser.error(f"max-minutes={args.max_minutes!r} must be finite and positive")
    try:
        from rl.critic_warmup import WarmupConfig
        from rl.critic_warmup_run import train_run
    except ModuleNotFoundError as error:
        if error.name == "torch":
            parser.error(
                "critic warm-up needs PyTorch; run pixi run -e train python scripts/train_critic_warmup.py with the same arguments, or install requirements-rl-locked.txt in Python 3.14 before training"
            )
        raise
    try:
        config = WarmupConfig(
            games_per_round=args.games_per_round,
            max_rounds=args.max_rounds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_grad_norm=args.max_grad_norm,
            patience=args.patience,
            ev_margin=args.ev_margin,
            loss_margin=args.loss_margin,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            discount_unit_ms=args.discount_unit_ms,
            reward_scale=args.reward_scale,
            max_ms=int(args.max_minutes * 60_000),
            max_decisions=args.max_decisions,
            seed=args.seed,
            workers=args.workers,
            simulator="csim" if args.csim else "python",
        )
        config.validate()
        if args.out.exists():
            raise ValueError(
                f"output {args.out} already exists; choose a fresh run folder"
            )
        with tracking(args, args.out, "critic-warmup-v1", asdict(config)):
            result = train_run(
                args.checkpoint, args.out, args.fit_seeds, args.probe_seeds, config
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(
        f"Stopped for {result['stop_reason']} after {result['rounds']} rounds; "
        f"best probe explained variance {result['best_explained_variance']} at round {result['best_round']}"
    )
    print(f"Checkpoints: {args.out / 'best.pt'}, {args.out / 'last.pt'}")
    return 0


def argparse_parser():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-seeds", type=int, nargs="+", default=DEFAULT_FIT_SEEDS)
    parser.add_argument(
        "--probe-seeds", type=int, nargs="+", default=DEFAULT_PROBE_SEEDS
    )
    parser.add_argument("--games-per-round", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--ev-margin", type=float, default=0.01)
    parser.add_argument("--loss-margin", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--discount-unit-ms", type=int, default=5000)
    parser.add_argument("--reward-scale", type=float, default=0.01)
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--csim",
        action="store_true",
        help="Play fit and probe games on the C world instead of the Python game.",
    )
    add_tracking_args(parser)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
