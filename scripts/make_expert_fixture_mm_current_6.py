"""Reproduce the waterless London expert fixture; --check compares frozen bytes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env import MiniMetroEnv  # noqa: E402
from harness.records.record import dumps_record  # noqa: E402
from harness.records.recorder import RecordingEnv  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "expert-record-v9-mm-current-6.json"


def play():
    env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-6"), checkpoint_every=20)
    env.reset(seed=1)
    for index, stations in enumerate(([0, 1, 2], [0, 1], [1, 2])):
        env.step({"type": "create_path", "stations": list(stations)}, dt_ms=0)
        env.step({"type": "assign_locomotive", "path_index": index}, dt_ms=0)
    for _ in range(220):
        if env.mediator.is_game_over:
            break
        if env.mediator.is_week_boundary_pending:
            env.step({"type": "choose_offer", "offer_index": 0}, dt_ms=0)
        else:
            env.step(dt_ms=1000)
    return env.record()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = dumps_record(play())
    if args.check:
        if text != FIXTURE.read_text(encoding="utf-8"):
            print(
                f"{FIXTURE}: differs; restore published rules instead of refreshing the fixture"
            )
            return 1
    else:
        FIXTURE.write_text(text, encoding="utf-8", newline="\n")
    print(f"{FIXTURE}: verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
