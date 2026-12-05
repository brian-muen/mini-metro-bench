"""Play a trained edit policy on a corpus's held-out seeds and compare with the expert.

Example:
    python scripts/play_policy.py output/edit-policy/run1/best.pt \\
        output/datasets/m6-edits --out output/edit-policy/run1-play --random-baseline

The seeds are the corpus's test split by default (seed group 9; ``--split validation``
for group 8), or ``--seeds`` for any others (no expert numbers then). The expert's
deliveries and game length come from the corpus manifest and its bundled records.
Each game is saved as a replayable v9 record under ``--out``; ``results.json`` holds
every row.
"""

from __future__ import annotations

import argparse
import json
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


def expert_games(corpora: list[Path], split: str) -> dict[int, dict]:
    """Seed -> expert deliveries, game over and game time for ``split`` runs."""

    games = {}
    for folder in corpora:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["runs"]:
            if "file" not in entry or entry["provenance"]["split"] != split:
                continue
            record_path = folder / entry["provenance"]["record_path"]
            record = json.loads(record_path.read_text(encoding="utf-8"))
            games[entry["seed"]] = {
                "deliveries": record["final_state"]["deliveries"],
                "game_over": record["final_state"]["game_over"],
                "time_ms": record["final_state"]["time_ms"],
                "run": entry["run"],
            }
    return games


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path, nargs="*", help="edit corpus folder(s)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--seeds", type=int, nargs="+", help="play these seeds instead")
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument(
        "--csim",
        action="store_true",
        help="evaluate greedily on the fast C simulator (no v9 records saved)",
    )
    parser.add_argument(
        "--random-baseline",
        action="store_true",
        help="also play each seed with uniformly random edits and gaps",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"--out {args.out} already exists; use a fresh folder")
    if args.csim and args.random_baseline:
        parser.error("--csim does not support --random-baseline")
    if not args.seeds and not args.corpus:
        parser.error("give corpus folder(s) to take test seeds from, or --seeds")
    require_rl_dependencies()
    from rl.play import play_game, policy_ranker, random_ranker  # noqa: E402
    from rl.training import load_policy  # noqa: E402

    csim_play_greedy = None
    if args.csim:
        csim_root = str(REPO_ROOT / "csim")
        if csim_root not in sys.path:
            sys.path.insert(0, csim_root)
        from csim_rollout import play_greedy as csim_play_greedy  # noqa: E402

    policy, meta = load_policy(args.checkpoint)
    expert = expert_games(args.corpus, args.split) if args.corpus else {}
    seeds = args.seeds or sorted(expert)
    if not seeds:
        print(f"the corpus has no {args.split} games to play", file=sys.stderr)
        return 2
    players = [("policy", lambda seed: policy_ranker(policy))]
    if args.random_baseline:
        players.append(("random", random_ranker))
    if args.csim:
        args.out.mkdir(parents=True)
    else:
        (args.out / "records").mkdir(parents=True)
    rows = []
    max_ms = int(args.max_minutes * 60_000)
    for seed in seeds:
        for label, make in players:
            if args.csim:
                result = csim_play_greedy(
                    policy, seed, meta["rules_preset"], max_ms
                )
            else:
                result, env = play_game(
                    make(seed),
                    seed,
                    meta["rules_preset"],
                    max_ms=max_ms,
                    meta={
                        "driver": f"edit-policy:{label}",
                        "checkpoint": str(args.checkpoint),
                    },
                )
                env.save(args.out / "records" / f"{label}-seed{seed}.json")
            rows.append({"player": label, **asdict(result)})
            ref = expert.get(seed)
            vs = (
                f"  expert {ref['deliveries']:4d} in {ref['time_ms'] / 1000:6.0f} s"
                if ref
                else ""
            )
            end = (
                "game over"
                if result.game_over
                else "stalled"
                if result.stalled
                else "time cap"
            )
            print(
                f"seed {seed:3d} {label:6s} {result.deliveries:4d} delivered in "
                f"{result.time_ms / 1000:6.0f} s ({end}; {result.edits} edits, "
                f"{result.rejected} rejected){vs}",
                flush=True,
            )
    for label, _ in players:
        mine = [r for r in rows if r["player"] == label]
        mean = sum(r["deliveries"] for r in mine) / len(mine)
        print(f"mean deliveries, {label}: {mean:.1f} over {len(mine)} games")
    if expert:
        mean = sum(expert[s]["deliveries"] for s in seeds if s in expert) / len(seeds)
        print(f"mean deliveries, expert: {mean:.1f} over {len(seeds)} games")
    (args.out / "results.json").write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "rules_preset": meta["rules_preset"],
                "corpus_digest": meta["corpus_digest"],
                "split": None if args.seeds else args.split,
                "max_ms": max_ms,
                "expert": {str(seed): ref for seed, ref in expert.items()},
                "games": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
