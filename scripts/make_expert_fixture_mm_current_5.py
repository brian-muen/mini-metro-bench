"""Regenerate the frozen mm-current-5 expert-record fixture, deterministically.

    python scripts/make_expert_fixture_mm_current_5.py            # rewrite the fixture
    python scripts/make_expert_fixture_mm_current_5.py --check    # exit 1 if it differs

The same scripted expert as ``make_expert_fixture_mm_current_3.py`` (three opening lines,
each new station appended to a line, free locomotives put to work, Interchange then New
Line then Carriage at each weekly boundary) plays ``mm-current-5``: mm-current-4 with
fixed weekday base passenger intervals on map ``classic@4``. The fixture guards the preset's
immutability; a rules change is a new preset version, never a fixture refresh.
``tests/game/test_rules_preset_5.py`` regenerates it and compares bytes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_expert_fixture_mm_current_3 as expert  # noqa: E402

from harness.records.record import dumps_record  # noqa: E402

FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "expert-record-v9-mm-current-5.json"
)
PRESET = "mm-current-5"
SEED = 1


def play(seed: int = SEED, weeks: int = expert.WEEKS):
    return expert.play(seed=seed, weeks=weeks, preset=PRESET)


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
