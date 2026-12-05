"""Regenerate the frozen mm-current-2 expert-record fixture, deterministically.

    python scripts/make_expert_fixture_mm_current_2.py            # rewrite the fixture
    python scripts/make_expert_fixture_mm_current_2.py --check    # exit 1 if it differs

A scripted expert plays four weeks of ``mm-current-2`` on seed 2: it builds three lines
on the three opening stations, then at each weekly boundary takes the offer it prefers
that week (a New Line, an Interchange or a Carriage, rotating), builds a fourth and fifth
line with the New Line offers using the free weekly locomotives, places each Interchange
on the first station without one, and attaches each Carriage to line 0. The fixture
guards the preset's immutability the way ``expert-record-v9-mm-current-1.json`` does: a
change to the preset's rules makes it stop replaying, and that is a new preset version,
never a fixture refresh. ``tests/game/test_rules_preset_2.py`` regenerates it and compares bytes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _path in (SRC_ROOT, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from env import MiniMetroEnv  # noqa: E402
from harness.records.record import dumps_record  # noqa: E402
from harness.records.recorder import RecordingEnv  # noqa: E402
from interchange import eligible_station_indices  # noqa: E402

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / ("expert-record-v9-mm-current-2.json")
)
SEED = 2
WEEKS = 4
OPENING_LINES = ([0, 1, 2], [0, 1], [1, 2])
EXTRA_LINE = [0, 2]
# Per boundary (week 1, 2, ...), the offer kinds in the order the expert wants them; the
# order rotates so one game exercises a New Line, an Interchange and a Carriage choice.
PREFERENCES = (
    ("new_line", "interchange", "carriage"),
    ("interchange", "carriage", "new_line"),
    ("carriage", "new_line", "interchange"),
    ("new_line", "carriage", "interchange"),
)


def play(seed: int = SEED, weeks: int = WEEKS) -> RecordingEnv:
    env = RecordingEnv(
        MiniMetroEnv(rules_preset="mm-current-2", dt_ms=17),
        meta={"driver": "scripted-fixture", "weeks": weeks},
    )
    env.reset(seed=seed)
    for index, stations in enumerate(OPENING_LINES):
        env.step({"type": "create_path", "stations": stations, "loop": index == 0})
        env.step({"type": "assign_locomotive", "path_index": index})
    mediator = env.mediator
    while not mediator.is_game_over and (
        mediator.week_index < weeks or mediator.is_week_boundary_pending
    ):
        if mediator.is_week_boundary_pending:
            kinds = [offer.kind.value for offer in mediator.current_offers]
            order = PREFERENCES[(mediator.week_index - 1) % len(PREFERENCES)]
            wanted = next(kind for kind in order if kind in kinds)
            env.step({"type": "choose_offer", "offer_index": kinds.index(wanted)})
            if wanted == "new_line":
                env.step({"type": "create_path", "stations": EXTRA_LINE, "loop": False})
                env.step(
                    {"type": "assign_locomotive", "path_index": len(mediator.paths) - 1}
                )
            elif wanted == "carriage":
                env.step({"type": "attach_carriage", "path_index": 0})
        elif mediator.interchange_inventory > 0:
            station = eligible_station_indices(mediator)[0]
            env.step({"type": "place_interchange", "station_index": station})
        else:
            env.step()
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args(argv)
    text = dumps_record(play().record())
    if args.check:
        if FIXTURE.read_text(encoding="utf-8") == text:
            print(f"{FIXTURE}: up to date")
            return 0
        print(f"{FIXTURE}: differs from a fresh run; the fixture is frozen")
        return 1
    FIXTURE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {FIXTURE} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
