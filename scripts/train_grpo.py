"""Fine-tune an edit-policy checkpoint with grouped delivery-reward GRPO.

Example: python scripts/train_grpo.py output/edit-policy/sol-bc-run1/best.pt
         --out output/edit-policy/sol-grpo-pilot --updates 8 --group-size 4

Continue after a completed update. Repeat the original settings and raise --updates.
best.pt and last.pt do not carry Adam state; runs saved before resume.pt cannot continue:
         python scripts/train_grpo.py --resume
         --out output/edit-policy/sol-grpo-pilot --updates 16
"""

from __future__ import annotations

import argparse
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "checkpoint",
        type=Path,
        nargs="?",
        help="Behaviour-cloning checkpoint. Omit this when using --resume.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue --out from its last completed update using resume.pt "
            "(Adam moments, minibatch order, and the selected checkpoint). "
            "Do not pass a checkpoint: best.pt and last.pt start a new Adam."
        ),
    )
    parser.add_argument(
        "--accept-source-change",
        action="store_true",
        help=(
            "Resume after a reviewed edit to policy or game source. "
            "The run records the new source digest. Only valid with --resume."
        ),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(300, 308)))
    parser.add_argument(
        "--validation-seeds",
        type=int,
        nargs="+",
        default=[8, 18, 28, 58, 68, 78, 88, 98],
    )
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument(
        "--whole-group-batch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Collate every decision in the group once per epoch. "
            "That is still one Adam step. "
            "--no-whole-group-batch scores chunks of --batch-size instead."
        ),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument("--validation-max-minutes", type=float, default=60.0)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Learning device: cpu or cuda[:index]. Rollout workers stay on CPU.",
    )
    parser.add_argument(
        "--csim",
        action="store_true",
        help="Play training and validation games on the C mm-current-12 world.",
    )
    add_tracking_args(parser)
    args = parser.parse_args(argv)
    for key in ("max_minutes", "validation_max_minutes"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(
                f"{key.replace('_', '-')}={value!r} must be finite and positive"
            )
    try:
        from rl.grpo_training import GRPOConfig, train_run
    except ModuleNotFoundError as error:
        if error.name == "torch":
            parser.error(
                "GRPO needs PyTorch; run pixi run -e train train-grpo with the same arguments, or install requirements-rl-locked.txt in Python 3.14 before training"
            )
        raise
    try:
        config = GRPOConfig(
            updates=args.updates,
            group_size=args.group_size,
            whole_group_batch=args.whole_group_batch,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            clip=args.clip,
            beta=args.beta,
            batch_size=args.batch_size,
            max_ms=int(args.max_minutes * 60_000),
            validation_max_ms=int(args.validation_max_minutes * 60_000),
            max_decisions=args.max_decisions,
            seed=args.seed,
            eval_every=args.eval_every,
            workers=args.workers,
            device=args.device,
        )
        config.validate()
        if args.resume:
            if args.checkpoint is not None:
                raise ValueError(
                    "resume continues the run in --out and does not take a checkpoint. "
                    f"Drop {args.checkpoint}; best.pt and last.pt store weights only and would start a new Adam."
                )
        elif args.checkpoint is None:
            raise ValueError(
                "pass a behaviour-cloning checkpoint, or pass --resume to continue an existing GRPO run"
            )
        elif args.out.exists():
            raise ValueError(
                f"output {args.out} already exists; choose a fresh run folder"
            )
        if args.accept_source_change and not args.resume:
            raise ValueError(
                "--accept-source-change is only used with --resume. A new run already records the current source."
            )
        with tracking(args, args.out, "grpo-outcome-graph-v1", asdict(config)):
            result = train_run(
                args.checkpoint,
                args.out,
                args.seeds,
                args.validation_seeds,
                config,
                resume=args.resume,
                accept_source_change=args.accept_source_change,
                simulator="csim" if args.csim else "python",
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(
        f"Best validation deliveries/game: {result['best_validation_mean']:.2f}; best update: {result['best_update']}"
    )
    print(f"Checkpoints: {args.out / 'best.pt'}, {args.out / 'last.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
