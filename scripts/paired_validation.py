"""Paired comparison of PPO runs on their shared validation maps.

Every run validates the same seeds, so per-map differences remove the map-to-map
spread (a hard map is hard for both runs). Compares each run to a reference run
or to its own baseline, pooling the validations in an update window.

Example: python scripts/paired_validation.py output/edit-policy/ppo3-wsd \
             output/edit-policy/ppo3-wsd-shape --from 2000
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def per_seed(path: Path) -> dict[int, float]:
    return {row["seed"]: row["deliveries"] for row in json.loads(path.read_text())}


def validations(run: Path, start: int, stop: int) -> dict[int, dict[int, float]]:
    out = {}
    for path in run.glob("validation-*.json"):
        update = int(path.stem.split("-")[1])
        if start <= update <= stop:
            out[update] = per_seed(path)
    return out


def summary(diffs: list[float]) -> str:
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / max(n - 1, 1))
    se = sd / math.sqrt(n)
    return f"{mean:+7.1f} ± {1.96 * se:5.1f} (95% CI, n={n} map-validations)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+", help="first run is the reference")
    parser.add_argument("--from", dest="start", type=int, default=0)
    parser.add_argument("--to", dest="stop", type=int, default=10**9)
    args = parser.parse_args()
    reference = validations(args.runs[0], args.start, args.stop)
    for run in args.runs:
        base = per_seed(run / "baseline-validation.json")
        mine = validations(run, args.start, args.stop)
        vs_base = [v - base[s] for u in mine for s, v in mine[u].items() if s in base]
        line = f"{run.name:22s} updates {min(mine, default=0)}-{max(mine, default=0)}  vs own baseline {summary(vs_base) if vs_base else 'n/a'}"
        if run != args.runs[0]:
            # Pair map-by-map at the same update, so both runs saw identical maps.
            pairs = [
                mine[u][s] - reference[u][s]
                for u in mine.keys() & reference.keys()
                for s in mine[u].keys() & reference[u].keys()
            ]
            line += f"\n{'':22s} vs {args.runs[0].name}: {summary(pairs) if pairs else 'no shared updates'}"
        print(line)


if __name__ == "__main__":
    main()
