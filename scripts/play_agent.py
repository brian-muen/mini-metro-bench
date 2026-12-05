"""Play one recorded game with any agent CLI and harness variant.

    pixi run play-agent --provider claude-code --model sonnet --seed 4
    pixi run play-agent --provider codex --seed 4
    pixi run play-agent --provider pi --model luna --variant r3-b --seed 4

Runs land in ``output/meta/results/<variant>@<provider>-<model>-<effort>/<split>/seed<N>/``
(or ``--out``),
where the dashboard (scripts/dashboard.py) and the variant registry (meta/registry.py) read them.
Variants that add tools through pi extensions play only with ``--provider pi``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from harness.providers import PROVIDERS  # noqa: E402
from harness.run import DEFAULT_PRESET, play_game  # noqa: E402
from meta.postmortem import write_postmortem  # noqa: E402
from meta.registry import resolve_harness  # noqa: E402
from meta.search import META, SPLITS  # noqa: E402


def run_folder(variant: str, provider: str, model: str, effort: str, seed: int) -> Path:
    """Effort is part of the name, so games at different efforts never share a folder."""
    split = next((name for name, seeds in SPLITS.items() if seed in seeds), "other")
    tag = f"{variant}@{provider}-{model}-{effort}"
    return META / "results" / tag / split / f"seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument(
        "--model", help="provider model key (default: the provider's configured model)"
    )
    parser.add_argument(
        "--effort", help="low, medium or high (default: the provider's)"
    )
    parser.add_argument(
        "--variant", default="base", help="a folder id under meta/variants"
    )
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--max-calls", type=int, default=2000)
    # Real seconds, not game seconds. A strong model at high effort can play for hours, and a
    # game the cap ends is only partial, so default to the harness maximum (24 h).
    parser.add_argument("--timeout", type=float, default=86400)
    parser.add_argument("--rules-preset", default=DEFAULT_PRESET)
    parser.add_argument(
        "--out", type=Path, help="run folder (default: filed by variant)"
    )
    parser.add_argument("--no-save-frames", action="store_true")
    args = parser.parse_args()

    agent = PROVIDERS[args.provider]
    model = args.model or agent.DEFAULT_MODEL
    effort = args.effort or agent.DEFAULT_EFFORT
    out = args.out or run_folder(args.variant, args.provider, model, effort, args.seed)
    result = play_game(
        out,
        provider=args.provider,
        model=model,
        effort=effort,
        variant=resolve_harness(args.variant).variant(),
        seed=args.seed,
        max_calls=args.max_calls,
        timeout_s=args.timeout,
        rules_preset=args.rules_preset,
        save_frames=not args.no_save_frames,
    )
    try:
        write_postmortem(out)
    except Exception as error:  # noqa: BLE001  (a diagnosis must not cost the game)
        (out / "postmortem.error.txt").write_text(f"{type(error).__name__}: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
