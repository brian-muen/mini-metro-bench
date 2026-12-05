"""Train the scored-edit graph policy by behaviour cloning on edit corpora.

Example:
    python scripts/train_bc.py output/datasets/m6-edits --out output/edit-policy/run1

Corpora are folders written by ``export_expert_dataset.py --edit-actions``; several
may be combined. Splits follow the exporter's seed groups, validation picks
``best.pt``, and the test split is not touched. ``--out`` must not exist yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _path in (SRC_ROOT, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rl.dependencies import require_rl_dependencies  # noqa: E402
from rl.tracking import add_tracking_args, tracking  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path, nargs="+", help="edit corpus folder(s)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--condition-return",
        action="store_true",
        help="return-conditioned BC: the policy sees each sample's game score; play with CONDITION_TARGET=<deliveries>",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "muon"),
        default="adamw",
        help="muon: Muon on linear weights (decoupled --weight-decay), AdamW on the rest",
    )
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--attention-layers",
        type=int,
        default=0,
        help="global-attention blocks after the graph layers (must match --init's)",
    )
    parser.add_argument(
        "--augment",
        choices=("none", "dihedral"),
        default="none",
        help="dihedral: random rotation/reflection of station positions per training sample",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="learning-rate schedule across epochs",
    )
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.0)
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="exponential moving average decay per optimizer step (0 = off, e.g. 0.995)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="save periodic epoch-NNN.pt (and ema-epoch-NNN.pt) checkpoints every N epochs",
    )
    parser.add_argument(
        "--init",
        type=Path,
        default=None,
        help="start from this checkpoint's weights (same --hidden and --layers) instead of a fresh init",
    )
    parser.add_argument(
        "--soft-weight",
        type=float,
        default=0.0,
        help="weight of the listwise soft-target loss on multi-future search labels",
    )
    parser.add_argument(
        "--soft-tau",
        type=float,
        default=0.0,
        help="temperature (deliveries) for multi-future soft targets; 0 = off",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exact-only",
        action="store_true",
        help="train and validate only on rows whose edits matched the full game state",
    )
    parser.add_argument(
        "--final-validation-only",
        action="store_true",
        help="validate once after the final epoch; best.pt is the final model",
    )
    parser.add_argument(
        "--sampling-weights",
        type=Path,
        help="JSON object of training sample ids to positive sampling weights; omitted ids have weight 1",
    )
    parser.add_argument(
        "--search-data",
        type=Path,
        nargs="+",
        default=[],
        help="folders of lookahead-search game logs (rl/search_data.py) added to the training split",
    )
    parser.add_argument(
        "--expert-weight",
        type=float,
        default=1.0,
        help="sampling weight multiplier for expert (non --search-data) samples, so mixing keeps the experts' style",
    )
    parser.add_argument(
        "--kind-weights",
        type=str,
        help="comma-separated edit-kind sampling weights, e.g. move_train=0.35,drop=2.0 (omitted kinds have weight 1)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="training device: auto (cuda if available else cpu), cpu, mps, or cuda[:index]",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="worker processes for loading corpus graphs (0 = auto, 1 = serial)",
    )
    add_tracking_args(parser)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(
            f"--out {args.out} already exists; use a fresh folder so checkpoints "
            "and metrics from different runs never mix"
        )
    if args.workers < 0:
        parser.error(f"--workers must be >= 0, got {args.workers}")
    if args.save_every < 0:
        parser.error(f"--save-every must be >= 0, got {args.save_every}")
    if args.sampling_weights is not None and args.kind_weights is not None:
        parser.error("use either --sampling-weights or --kind-weights, not both")
    require_rl_dependencies()
    from rl.edit_actions import EDIT_KINDS  # noqa: E402
    from rl.training import (  # noqa: E402  (needs torch)
        TrainConfig,
        describe_corpus,
        load_corpus,
        resolve_bc_device,
        train,
    )

    try:
        device = resolve_bc_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    if device.type == "cuda":
        # The host only collates small tensors and launches kernels; a full
        # pool of intra-op threads just contends with itself and other jobs.
        from torch import set_num_threads

        set_num_threads(2)

    kind_weight_map: dict[str, float] = {}
    if args.kind_weights is not None:
        for item in args.kind_weights.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                parser.error(
                    f"invalid --kind-weights entry {item!r}; expected kind=weight"
                )
            kind, raw = item.split("=", 1)
            kind = kind.strip()
            if kind not in EDIT_KINDS:
                parser.error(
                    f"unknown edit kind {kind!r} in --kind-weights; expected one of {EDIT_KINDS}"
                )
            try:
                value = float(raw)
            except ValueError:
                parser.error(f"invalid weight {raw!r} for kind {kind!r}")
            if not math.isfinite(value) or value <= 0:
                parser.error(f"weight for kind {kind!r} must be finite and > 0")
            kind_weight_map[kind] = value

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        layers=args.layers,
        seed=args.seed,
        exact_only=args.exact_only,
        dropout=args.dropout,
        lr_schedule=args.lr_schedule,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=args.min_lr_ratio,
        max_grad_norm=args.max_grad_norm,
        ema_decay=args.ema_decay,
        soft_weight=args.soft_weight,
        attention_layers=args.attention_layers,
        augment=args.augment,
        optimizer=args.optimizer,
        condition_return=args.condition_return,
    )
    if args.soft_tau > 0:
        os.environ["SOFT_TAU"] = str(args.soft_tau)
    try:
        corpus = load_corpus(
            args.corpus,
            exact_only=args.exact_only,
            workers=args.workers or None,
        )
    except ValueError as error:
        print(f"cannot load corpus: {error}", file=sys.stderr)
        return 2
    if args.search_data:
        from rl.search_data import load_search_samples  # noqa: E402

        try:
            extra, search_digest, games = load_search_samples(
                args.search_data, corpus.rules_preset, workers=args.workers or None
            )
        except ValueError as error:
            print(f"cannot load search data: {error}", file=sys.stderr)
            return 2
        print(f"search data: {len(extra)} samples from {games} games")
        corpus.splits["train"] += extra
        corpus.runs += games
        corpus.digest = hashlib.sha256(
            f"{corpus.digest}+search:{search_digest}".encode()
        ).hexdigest()
    weights = None
    sampling = {
        "sampling_with_replacement": (
            args.sampling_weights is not None or bool(kind_weight_map)
        ),
        "final_validation_only": args.final_validation_only,
    }
    if kind_weight_map:
        weights = [
            kind_weight_map.get(sample.kind, 1.0)
            for sample in corpus.splits["train"]
        ]
        sampling.update(
            {
                "kind_weights": kind_weight_map,
                "weighted_samples": sum(w != 1 for w in weights),
                "training_samples": len(weights),
                "weight_sum": sum(weights),
            }
        )
    if args.sampling_weights is not None:
        try:
            data = args.sampling_weights.read_bytes()
            overrides = json.loads(data)
            ids = {sample.sample_id for sample in corpus.splits["train"]}
            if not isinstance(overrides, dict):
                raise ValueError(
                    "expected a JSON object mapping training sample ids to weights"
                )
            unknown = set(overrides) - ids
            if unknown:
                raise ValueError(
                    f"ids are not in the training split: {sorted(unknown)[:5]}; use training ids only"
                )
            if any(
                type(w) not in (int, float) or not math.isfinite(w) or w <= 0
                for w in overrides.values()
            ):
                raise ValueError(
                    "weights must be finite positive numbers; use 1 for normal exposure"
                )
            weights = [
                overrides.get(sample.sample_id, 1.0)
                for sample in corpus.splits["train"]
            ]
            sampling.update(
                {
                    "weights_sha256": hashlib.sha256(data).hexdigest(),
                    "weighted_samples": sum(w != 1 for w in weights),
                    "training_samples": len(weights),
                    "weight_sum": sum(weights),
                }
            )
        except (OSError, ValueError) as error:
            print(
                f"cannot read sampling weights {args.sampling_weights}: {error}",
                file=sys.stderr,
            )
            return 2
    if args.expert_weight != 1.0:
        if not (math.isfinite(args.expert_weight) and args.expert_weight > 0):
            parser.error("--expert-weight must be finite and > 0")
        base = weights or [1.0] * len(corpus.splits["train"])
        weights = [
            w * (1.0 if s.sample_id.startswith("search:") else args.expert_weight)
            for w, s in zip(base, corpus.splits["train"])
        ]
        sampling.update(
            {
                "sampling_with_replacement": True,
                "expert_weight": args.expert_weight,
                "training_samples": len(weights),
                "weight_sum": sum(weights),
            }
        )
    print(f"{describe_corpus(corpus)} (device: {device})")
    try:
        with tracking(
            args,
            args.out,
            "edit-bc",
            {
                **asdict(config),
                **sampling,
                "device": str(device),
                "rules_preset": corpus.rules_preset,
                "corpus_digest": corpus.digest,
            },
        ):
            args.out.mkdir(parents=True)
            (args.out / "run.json").write_text(
                json.dumps(
                    {
                        "corpus": [str(path) for path in args.corpus],
                        "corpus_digest": corpus.digest,
                        "rules_preset": corpus.rules_preset,
                        "device": str(device),
                        "config": asdict(config),
                        "sampling": sampling,
                        "init": None if args.init is None else str(args.init),
                        "search_data": [str(p) for p in args.search_data or []],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            result = train(
                corpus,
                config,
                args.out,
                sampling_weights=weights,
                final_validation_only=args.final_validation_only,
                device=str(device),
                save_every=args.save_every,
                init=args.init,
            )
    except ValueError as error:
        print(f"cannot train: {error}", file=sys.stderr)
        return 2
    best = result["best"]
    print(
        f"best epoch {best['epoch']}: validation top1 {best['validation']['top1']:.3f}, "
        f"top5 {best['validation']['top5']:.3f}; by kind:"
    )
    for kind, row in best["validation"]["top1_by_kind"].items():
        print(f"  {kind:20s} {row['top1']:.3f}  ({row['samples']} samples)")
    print(f"checkpoints: {args.out / 'best.pt'}, {args.out / 'last.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
