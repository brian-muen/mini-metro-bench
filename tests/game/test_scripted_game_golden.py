"""Whole scripted games still reproduce the digests the pre-optimization simulator gave.

``scripts/fixtures/scripted-game-golden.json`` was recorded with commit 781d3f8,
before the simulator speedups (graph cache, deferred fleet check, gated stop
oracle, narrowed oracle snapshot, observation-free idle ticks). Every 240 calls
it holds the full-state digest, so any later change that alters one tick of
these games fails here with the first diverging checkpoint. Two of the games
also replace and remove lines under riders (``churn_lines``), the edits that
replan passengers mid-trip. Regenerate it only for an intended rule change,
never to make a speedup pass.
"""

import json
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from tests.game.scripted_line_driver import play

GOLDEN = (
    Path(__file__).resolve().parents[2] / "scripts/fixtures/scripted-game-golden.json"
)


class ScriptedGameGoldenTest(unittest.TestCase):
    def test_games_match_the_pre_optimization_digests(self):
        games = json.loads(GOLDEN.read_text())["games"]
        self.assertEqual(len(games), 4)
        self.assertEqual(sum(game["churn"] for game in games), 2)
        for expected in games:
            label = f"{expected['preset']} seed {expected['seed']}"
            if expected["churn"]:
                label += " with line churn"
            with self.subTest(game=label):
                actual = play(
                    expected["preset"],
                    expected["seed"],
                    expected["minutes"],
                    churn=expected["churn"],
                )
                for want, got in zip(expected["checkpoints"], actual["checkpoints"]):
                    self.assertEqual(
                        got,
                        want,
                        f"{label} diverges by call {want['call']}; the simulator "
                        "no longer reproduces the recorded game",
                    )
                self.assertEqual(
                    len(actual["checkpoints"]),
                    len(expected["checkpoints"]),
                    f"{label} matched every shared checkpoint but recorded a "
                    "different number of them",
                )
                self.assertEqual(actual, expected, label)


if __name__ == "__main__":
    unittest.main()
