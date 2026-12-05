"""A game folder is taken over by a reconnecting MCP server only while no game call was made;
once a call is recorded, a second server must refuse to reset the game."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from harness.tools import GameTools  # noqa: E402


class ReconnectTest(unittest.TestCase):
    def test_a_probe_with_no_calls_lets_the_serving_process_take_the_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            GameTools(run, seed=10)  # the probe: writes a record, makes no call
            GameTools(run, seed=10)  # the serving process reuses the folder

    def test_a_probe_that_disconnected_with_no_calls_lets_the_serving_process_take_the_folder(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            GameTools(run, seed=10)  # the first start: writes a record, makes no call
            summary = json.loads((run / "summary.json").read_text())
            summary["termination"] = "disconnected"  # the CLI closed that process
            (run / "summary.json").write_text(json.dumps(summary))
            GameTools(run, seed=10)  # the second start reuses the folder

    def test_a_folder_with_game_calls_is_never_taken_over(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            GameTools(run, seed=10)
            summary = json.loads((run / "summary.json").read_text())
            summary["tool_calls"] = 3
            (run / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "game calls"):
                GameTools(run, seed=10)


if __name__ == "__main__":
    unittest.main()
