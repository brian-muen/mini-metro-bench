"""Build the sandbox a proposer works in: trajectories, scores and candidates, nothing else.

The proposer is run with this folder as its only workspace. It holds the tuning-split game
trajectories (what the player saw and did), the score table, every earlier candidate, pi's
extension docs, and the game proxy extension (to see how ``metroCall`` is wired). It holds no
game source, rules documents, held-out or test results; ``audit.py`` flags any tool call that
reaches outside it.

    proposer_view.py ROUND          builds output/meta/proposer_view/r<ROUND>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from meta.search import META, ROOT, table

BRIEF = Path(__file__).with_name("proposer_brief.md")
PI_DOCS = (
    Path(
        subprocess.run(
            ["npm", "root", "-g"], capture_output=True, text=True
        ).stdout.strip()
    )
    / "@earendil-works"
    / "pi-coding-agent"
    / "docs"
)
TRAJECTORY_FILES = ("tools.jsonl", "agent.jsonl", "summary.json")


def build(round_: int) -> Path:
    view = META / "proposer_view" / f"r{round_}"
    if view.exists():
        shutil.rmtree(view)
    (view / "staging").mkdir(parents=True)
    shutil.copytree(META / "candidates", view / "candidates")
    for run in (META / "results").glob("*/tune/seed*"):
        if "@" in run.parts[-3]:  # other models' runs are not this loop's evidence
            continue
        target = view / "results" / run.parts[-3] / run.parts[-2] / run.parts[-1]
        target.mkdir(parents=True)
        for name in TRAJECTORY_FILES:
            if (run / name).exists():
                shutil.copy(run / name, target / name)
    rows = [r for r in table() if r["split"] == "tune"]
    (view / "scores.txt").write_text(
        "\n".join(
            f"{r['candidate']:<22}mean={r['mean']:<8}per-seed={r['deliveries']}"
            for r in rows
        )
        + "\n"
    )
    docs = view / "docs"
    docs.mkdir()
    for name in ("extensions.md", "sdk.md"):
        if (PI_DOCS / name).exists():
            shutil.copy(PI_DOCS / name, docs / name)
    shutil.copy(
        ROOT / "harness" / "providers" / "pi_extension.ts",
        docs / "game_proxy_extension.ts",
    )
    shutil.copy(BRIEF, view / "BRIEF.md")
    return view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int)
    print(build(parser.parse_args().round))


if __name__ == "__main__":
    sys.exit(main())
