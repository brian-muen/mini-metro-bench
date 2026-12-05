"""Fine-tune an edit-policy checkpoint with actor-critic delivery-reward PPO.

Example: python scripts/train_ppo.py output/edit-policy/sol-bc-run1/best.pt
         --out output/edit-policy/sol-ppo-pilot --updates 8 --games-per-update 4

Start from Kaiming uniform weights, with no behaviour-cloning checkpoint:
         python scripts/train_ppo.py --from-scratch
         --out output/edit-policy/sol-ppo-scratch --updates 8 --csim --device cuda

Cut each city after 128 decisions and continue it next update. 0 plays until it dies:
         python scripts/train_ppo.py --from-scratch --decisions-per-game 128
         --out output/edit-policy/sol-ppo-h128 --updates 8 --csim --device cuda

Tether the actor to a frozen pretrained policy. The coefficient is Video PreTraining's
ρ KL(π_pt || π_θ), multiplied by --reference-kl-decay after each update:
         python scripts/train_ppo.py output/edit-policy/sol-critic-warmup2/best.pt
         --reference output/edit-policy/sol-bc-run1/best.pt
         --reference-kl-coef 0.2 --reference-kl-decay 0.9995
         --out output/edit-policy/sol-ppo-tether1 --updates 16 --games-per-update 4

Continue after a completed update. Repeat the original settings and raise --updates.
best.pt and last.pt do not carry Adam state; runs saved before resume.pt cannot continue:
         python scripts/train_ppo.py --resume
         --out output/edit-policy/sol-ppo-pilot --updates 16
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
        help="Behaviour-cloning checkpoint. Omit this with --resume or --from-scratch.",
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
        "--from-scratch",
        action="store_true",
        help=(
            "Start from a new EditPolicy. Linear and embedding weights are "
            "Kaiming uniform. Do not pass a checkpoint."
        ),
    )
    parser.add_argument(
        "--decisions-per-game",
        type=int,
        default=0,
        help=(
            "Decisions to take from each city before an update. 0 plays until "
            "the city dies. A positive count cuts a living city and continues "
            "it next update; a city that dies is replaced."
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
    parser.add_argument("--games-per-update", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--lr-schedule",
        choices=("cosine", "wsd"),
        default="cosine",
        help="cosine decays to 0 over --updates; wsd warms up, holds, then decays linearly.",
    )
    parser.add_argument("--lr-warmup-frac", type=float, default=0.0)
    parser.add_argument("--lr-decay-frac", type=float, default=0.2)
    parser.add_argument(
        "--shaping-timer-coef",
        type=float,
        default=0.0,
        help="Danger potential weight on sum of (overcrowding timer / limit)^2, in deliveries. 0 = off.",
    )
    parser.add_argument(
        "--shaping-unconnected-coef",
        type=float,
        default=0.0,
        help="Danger potential weight per station on no line, in deliveries.",
    )
    parser.add_argument(
        "--shaping-cap",
        type=float,
        default=40.0,
        help="Danger is clipped here; every game-over state gets potential -cap.",
    )
    parser.add_argument(
        "--shaping-line-coef",
        type=float,
        default=0.0,
        help="Line potential: deliveries per line in use (up to --shaping-line-cap). 0 = off.",
    )
    parser.add_argument("--shaping-line-cap", type=int, default=6)
    parser.add_argument("--gail-coef", type=float, default=0.0,
                        help="state-only GAIL reward per game second (rl/gail.py); 0 = off")
    parser.add_argument("--gail-expert", nargs="+", default=[],
                        help="expert corpus folders the GAIL discriminator treats as expert states")
    parser.add_argument("--gail-steps", type=int, default=8)
    parser.add_argument(
        "--force-new-line-p",
        type=float,
        default=0.0,
        help="Horizon rollouts: chance the environment takes an offered New Line itself (not a policy decision).",
    )
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--discount-unit-ms", type=int, default=5000)
    parser.add_argument("--reward-scale", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument(
        "--reference",
        type=Path,
        help=(
            "Frozen pretrained policy for the reference KL. Required when "
            "--reference-kl-coef is positive. Its non-value weights must match "
            "the training checkpoint."
        ),
    )
    parser.add_argument("--reference-kl-coef", type=float, default=0.0)
    parser.add_argument(
        "--reference-kl-decay",
        type=float,
        default=1.0,
        help=(
            "Multiply --reference-kl-coef by this after each update. "
            "0.9995 is the Video PreTraining schedule; 1 keeps the coefficient fixed."
        ),
    )
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument("--validation-max-minutes", type=float, default=60.0)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument(
        "--accept-source-change",
        action="store_true",
        help=(
            "Resume after a reviewed source edit. Required when the game or "
            "policy files changed since resume.pt was written."
        ),
    )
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
    parser.add_argument(
        "--stale-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Play the next group while Adam runs, on the weights from before that step. "
            "--no-stale-overlap waits until Adam finishes."
        ),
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
        from rl.ppo import PPOConfig, train_run
    except ModuleNotFoundError as error:
        if error.name == "torch":
            parser.error(
                "PPO needs PyTorch; run pixi run -e train train-ppo with the same arguments, or install requirements-rl-locked.txt in Python 3.14 before training"
            )
        raise
    try:
        config = PPOConfig(
            updates=args.updates,
            games_per_update=args.games_per_update,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            clip=args.clip,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            discount_unit_ms=args.discount_unit_ms,
            reward_scale=args.reward_scale,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            reference_kl_coef=args.reference_kl_coef,
            reference_kl_decay=args.reference_kl_decay,
            max_grad_norm=args.max_grad_norm,
            target_kl=args.target_kl,
            batch_size=args.batch_size,
            max_ms=int(args.max_minutes * 60_000),
            validation_max_ms=int(args.validation_max_minutes * 60_000),
            max_decisions=args.max_decisions,
            seed=args.seed,
            eval_every=args.eval_every,
            workers=args.workers,
            device=args.device,
            stale_overlap=args.stale_overlap,
            decisions_per_game=args.decisions_per_game,
            lr_schedule=args.lr_schedule,
            lr_warmup_frac=args.lr_warmup_frac,
            lr_decay_frac=args.lr_decay_frac,
            shaping_timer_coef=args.shaping_timer_coef,
            shaping_unconnected_coef=args.shaping_unconnected_coef,
            shaping_cap=args.shaping_cap,
            shaping_line_coef=args.shaping_line_coef,
            shaping_line_cap=args.shaping_line_cap,
            gail_coef=args.gail_coef,
            gail_expert=tuple(args.gail_expert),
            gail_steps=args.gail_steps,
            force_new_line_p=args.force_new_line_p,
        )
        config.validate()
        if args.from_scratch:
            if args.resume:
                raise ValueError(
                    "--from-scratch starts a new Kaiming uniform policy. "
                    "Drop --resume; that flag continues resume.pt."
                )
            if args.checkpoint is not None:
                raise ValueError(
                    "--from-scratch does not load a checkpoint. "
                    f"Omit {args.checkpoint}."
                )
            if args.reference is not None or args.reference_kl_coef > 0:
                raise ValueError(
                    "--from-scratch has no behaviour-cloning actor to tether. "
                    "Omit --reference and leave --reference-kl-coef at 0, "
                    "or start from a behaviour-cloning checkpoint."
                )
        elif args.resume:
            if args.checkpoint is not None:
                raise ValueError(
                    "resume continues the run in --out and does not take a checkpoint. "
                    f"Drop {args.checkpoint}; best.pt and last.pt store weights only and would start a new Adam."
                )
        elif args.checkpoint is None:
            raise ValueError(
                "pass a behaviour-cloning checkpoint, pass --from-scratch for "
                "Kaiming uniform weights, or pass --resume to continue an existing PPO run"
            )
        elif args.out.exists():
            raise ValueError(
                f"output {args.out} already exists; choose a fresh run folder"
            )
        if args.reference_kl_coef > 0 and args.reference is None and not args.resume:
            raise ValueError(
                "a positive --reference-kl-coef needs --reference, the frozen "
                "pretrained policy. The untethered run uses coefficient 0 and no --reference."
            )
        if args.reference_kl_coef == 0 and args.reference is not None:
            raise ValueError(
                "--reference was set but --reference-kl-coef is 0, so the frozen "
                "policy would not enter the loss. Pass --reference-kl-coef 0.2 for "
                "the Sol tether, or omit --reference."
            )
        if args.accept_source_change and not args.resume:
            raise ValueError(
                "--accept-source-change is only used with --resume. A new run already records the current source."
            )
        if args.resume and args.reference is not None:
            raise ValueError(
                "resume reloads reference.pt from the run folder. Omit --reference "
                "and repeat --reference-kl-coef and --reference-kl-decay."
            )
        with tracking(args, args.out, "ppo-gae-graph-v1", asdict(config)):
            result = train_run(
                args.checkpoint,
                args.out,
                args.seeds,
                args.validation_seeds,
                config,
                resume=args.resume,
                reference_checkpoint=args.reference,
                accept_source_change=args.accept_source_change,
                simulator="csim" if args.csim else "python",
                from_scratch=args.from_scratch,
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
