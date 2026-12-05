"""Regenerate the frozen mm-current-3 expert-record fixture, deterministically.

    python scripts/make_expert_fixture_mm_current_3.py            # rewrite the fixture
    python scripts/make_expert_fixture_mm_current_3.py --check    # exit 1 if it differs

A scripted expert plays ``mm-current-3`` (London's clock, timer, station schedule and
offer weights) on seed 1 for up to four of its 140 s weeks: it builds three lines on the
three opening stations, appends each newly opened station to the lines in turn, puts every free locomotive on
the line with the fewest trains, and at
each weekly boundary takes the offer it prefers that week (Interchange first once one is
offered, then a New Line, then a Carriage), placing each Interchange on the busiest
station and attaching each Carriage to line 0. The fixture guards the preset's
immutability like the mm-current-1 and -2 fixtures: a change to the preset's rules makes
it stop replaying, and that is a new preset version, never a fixture refresh.
``tests/game/test_rules_preset_3_surfaces.py`` regenerates it and compares bytes.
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
    Path(__file__).resolve().parent / "fixtures" / "expert-record-v9-mm-current-3.json"
)
SEED = 1
WEEKS = 4
OPENING_LINES = ([0, 1, 2], [0, 1], [1, 2])
PREFERENCES = ("interchange", "new_line", "carriage")


def _indices(mediator, path) -> list[int]:
    position = {station.id: i for i, station in enumerate(mediator.stations)}
    return [position[station.id] for station in path.stations]


def _busiest_eligible(mediator) -> int:
    return max(
        eligible_station_indices(mediator),
        key=lambda i: (len(mediator.stations[i].passengers), -i),
    )


def play(
    seed: int = SEED, weeks: int = WEEKS, preset: str = "mm-current-3"
) -> RecordingEnv:
    env = RecordingEnv(
        MiniMetroEnv(rules_preset=preset, dt_ms=17),
        meta={"driver": "scripted-fixture", "weeks": weeks},
    )
    env.reset(seed=seed)
    for index, stations in enumerate(OPENING_LINES):
        env.step({"type": "create_path", "stations": stations, "loop": False})
        env.step({"type": "assign_locomotive", "path_index": index})
    mediator = env.mediator
    covered = len(mediator.stations)
    while not mediator.is_game_over and (
        mediator.week_index < weeks or mediator.is_week_boundary_pending
    ):
        if mediator.is_week_boundary_pending:
            kinds = [offer.kind.value for offer in mediator.current_offers]
            wanted = next((kind for kind in PREFERENCES if kind in kinds), kinds[0])
            env.step({"type": "choose_offer", "offer_index": kinds.index(wanted)})
            if wanted == "new_line":
                env.step({"type": "create_path", "stations": [0, 2], "loop": False})
                env.step(
                    {"type": "assign_locomotive", "path_index": len(mediator.paths) - 1}
                )
            elif wanted == "carriage":
                env.step({"type": "attach_carriage", "path_index": 0})
        elif mediator.available_locomotives > 0:
            line = min(
                range(len(mediator.paths)), key=lambda i: len(mediator.paths[i].metros)
            )
            env.step({"type": "assign_locomotive", "path_index": line})
        elif mediator.interchange_inventory > 0:
            station = _busiest_eligible(mediator)
            env.step({"type": "place_interchange", "station_index": station})
        elif len(mediator.stations) > covered:
            line = covered % len(mediator.paths)
            path = mediator.paths[line]
            stations = _indices(mediator, path) + [covered]
            env.step(
                {
                    "type": "replace_path",
                    "path_index": line,
                    "stations": stations,
                    "loop": False,
                }
            )
            covered += 1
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
