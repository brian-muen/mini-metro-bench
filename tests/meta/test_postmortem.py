"""Post-mortems: how a finished game ended, read from its tool log, and the failure-mode table built from them."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import meta  # noqa: F401,E402
from entity.passenger import Passenger  # noqa: E402
from harness.tools import GameTools  # noqa: E402
from meta.postmortem import (  # noqa: E402
    categorize,
    parse_state,
    postmortem,
    write_postmortem,
)


def lost_game(directory: Path) -> Path:
    """A real game lost at a station on no line: S2 is left unconnected and crowded."""

    run = directory / "run"
    tools = GameTools(run, seed=4, rules_preset="mini-metro-env")
    (run / "run.json").write_text(
        json.dumps({"variant": "h", "model": "m", "effort": "low", "seed": 4})
    )
    tools.call(
        "act", {"actions": [{"type": "create_path", "stations": [0, 1], "loop": False}]}
    )
    mediator = tools.env.mediator
    for _ in range(9):
        # Registered as the game's own spawner does, so the saved record stays valid.
        passenger = Passenger(mediator.stations[0].shape)
        mediator.stations[2].add_passenger(passenger)
        mediator.passengers.append(passenger)
    for _ in range(4):
        tools.call("advance", {"seconds": 30})
        if mediator.is_game_over:
            break
    (run / "result.json").write_text(json.dumps({**tools.summary(), "aborted": None}))
    return run


class TestParse(unittest.TestCase):
    def test_a_state_text_becomes_stations_lines_and_resources(self):
        text = (
            "Game time 655.0 s. Delivered 399.\n\nStations:\n"
            "S0 rect at (1400, 1150); waiting: circle x2, cross x4; overcrowding timer 10.0 of 47 s\n"
            "S1 INTERCHANGE circle at (900, 300); waiting: none; overcrowding timer 0.0 of 47 s\n\nLines:\n"
            "L0: stations [0, 1] loop; trains 2, carriages 1; train 0 running, 6 riders, on hop 0 (S0-S1) at 0.40, heading to S1\n\n"
            "Resources: lines in use: 1 of 3 unlocked; 2 more lines can be unlocked; locomotives available: 1; "
            "carriages available: 0; tunnels available: 2\n"
        )
        st = parse_state(text)
        self.assertEqual(st["time_s"], 655.0)
        self.assertEqual(
            st["stations"][0],
            {
                "id": 0,
                "shape": "rect",
                "interchange": False,
                "x": 1400,
                "y": 1150,
                "waiting": 6,
                "wants": {"circle": 2, "cross": 4},
                "timer": 10.0,
            },
        )
        self.assertTrue(st["stations"][1]["interchange"])
        self.assertEqual(st["lines"][0]["stations"], [0, 1])
        self.assertTrue(st["lines"][0]["loop"])
        self.assertEqual(
            (st["lines"][0]["trains"], st["lines"][0]["carriages"]), (2, 1)
        )
        self.assertEqual(
            (st["lines_used"], st["lines_unlocked"], st["locos"], st["tunnels"]),
            (1, 3, 1, 2),
        )


class TestPostmortem(unittest.TestCase):
    def test_a_game_lost_at_an_unconnected_station_is_labelled_so(self):
        with tempfile.TemporaryDirectory() as directory:
            run = lost_game(Path(directory))
            report = postmortem(run)
            self.assertTrue(report["ended"])
            self.assertEqual(report["killer"]["id"], 2)
            self.assertEqual(report["killer"]["lines"], [])
            self.assertEqual(report["category"], "unconnected station")
            self.assertIn("unused line slot", report["flags"])
            self.assertGreater(
                report["killer"]["crisis_s"],
                40,
                "overcrowded from the first advance to the end",
            )
            write_postmortem(run)
            self.assertEqual(
                json.loads((run / "postmortem.json").read_text())["category"],
                "unconnected station",
            )

    def test_an_unfinished_game_gets_no_diagnosis(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            tools = GameTools(run, seed=4, rules_preset="mini-metro-env")
            tools.call("observe", {})
            (run / "result.json").write_text(
                json.dumps({**tools.summary(), "aborted": "network"})
            )
            self.assertEqual(
                postmortem(run),
                {
                    "ended": False,
                    "why": "the game did not reach game over (aborted: network)",
                },
            )


class TestCategories(unittest.TestCase):
    def killer(self, lines, timers=1):
        return categorize({"lines": lines}, timers_running=timers)

    def test_each_ending_gets_one_category(self):
        self.assertEqual(self.killer([]), "unconnected station")
        self.assertEqual(self.killer([{"length": 14}]), "long single line")
        self.assertEqual(self.killer([{"length": 6}]), "single line")
        self.assertEqual(
            self.killer([{"length": 14}, {"length": 9}]), "under-served transfer"
        )
        self.assertEqual(
            self.killer([{"length": 6}, {"length": 9}], timers=12), "network collapse"
        )
        self.assertEqual(
            self.killer([], timers=12),
            "unconnected station",
            "a station on no line outranks collapse",
        )


class TestFailureTable(unittest.TestCase):
    def test_the_registry_counts_each_harness_and_models_endings(self):
        from meta.registry import failure_table

        with tempfile.TemporaryDirectory() as directory:
            lost_game(Path(directory) / "h@m" / "heldout")
            row = {
                "name": "h@m/heldout/run",
                "harness": "h",
                "model": "m",
                "thinking": "low",
                "observation": 2,
                "status": "game over",
            }
            text = "\n".join(failure_table([row], Path(directory)))
        self.assertIn("| h | m | low | 2 | 1 | unconnected station 1 |", text)
        self.assertIn("unused line slot 1", text)


if __name__ == "__main__":
    unittest.main()
