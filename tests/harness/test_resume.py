"""A game cut off partway (a usage limit, a crash) resumes from its own record: the game server
replays every recorded call, so the resumed game is the game that was being played, and it
plays on exactly as if it had never stopped."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import harness  # noqa: E402,F401  (puts src/ on sys.path for the game modules)
import harness.tools as tools_module  # noqa: E402
from harness.records.record import load_record  # noqa: E402
from harness.tools import GameTools  # noqa: E402

LINE = {"type": "create_path", "stations": [0, 1, 2], "loop": False}
BEFORE = [
    ("act", {"actions": [LINE]}),
    ("advance", {"seconds": 7.3}),
    ("advance", {"seconds": 4}),
]
AFTER = [("advance", {"seconds": 9.9}), ("observe", {}), ("advance", {"seconds": 6})]


def _play(tools: GameTools, calls) -> None:
    for name, arguments in calls:
        result = tools.call(name, arguments)
        assert not result.get("isError"), result


def _state(run: Path) -> tuple:
    summary = json.loads((run / "summary.json").read_text())
    record = load_record(run / "record.json")
    calls = [(c.action, c.dt_ms, c.ok) for c in record.calls]
    keep = (
        "deliveries",
        "sim_time_ms",
        "sim_steps",
        "tool_calls",
        "turns",
        "rejected_actions",
    )
    return {k: summary[k] for k in keep}, calls, record.final_state


class ResumeTest(unittest.TestCase):
    def test_a_resumed_game_continues_exactly_where_it_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            straight, cut = Path(directory) / "straight", Path(directory) / "cut"

            whole = GameTools(straight, seed=3)
            _play(whole, BEFORE + AFTER)
            whole.close()

            first = GameTools(cut, seed=3)
            _play(first, BEFORE)
            first.close()  # the agent was cut off here
            resumed = GameTools(cut, seed=3, resume=True)
            self.assertEqual(resumed.calls, len(BEFORE))
            _play(resumed, AFTER)
            resumed.close()

            self.assertEqual(_state(cut), _state(straight))

    def test_a_resumed_game_keeps_its_call_log_in_one_file(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            first = GameTools(run, seed=3)
            _play(first, BEFORE)
            first.close()
            resumed = GameTools(run, seed=3, resume=True)
            _play(resumed, AFTER)
            rows = [
                json.loads(line)
                for line in (run / "tools.jsonl").read_text().splitlines()
            ]
        self.assertEqual(
            [r["call"] for r in rows], list(range(1, len(BEFORE + AFTER) + 1))
        )

    def test_resuming_with_another_seed_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            first = GameTools(run, seed=3)
            _play(first, BEFORE)
            first.close()
            with self.assertRaisesRegex(ValueError, "seed 3.*seed 4"):
                GameTools(run, seed=4, resume=True)

    def test_resuming_a_folder_with_no_game_starts_a_new_one(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            tools = GameTools(run, seed=3, resume=True)
            self.assertEqual(tools.calls, 0)
            self.assertEqual(tools.env.mediator.time_ms, 0)


class SlowResumeTest(unittest.TestCase):
    """A long game takes minutes to replay. The server must answer at once anyway: agy drops an
    MCP server that is slow to start, and the resumed session then has no game tools."""

    def _cut_game(self, run: Path) -> bytes:
        first = GameTools(run, seed=3)
        _play(first, BEFORE)
        first.close()
        return (run / "record.json").read_bytes()

    def test_a_resuming_server_answers_before_its_replay_finishes(self):
        release = threading.Event()
        real = tools_module._replay

        def slow(*args, **kwargs):
            release.wait(10)
            return real(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            self._cut_game(run)
            with mock.patch.object(tools_module, "_replay", slow):
                resumed = GameTools(run, seed=3, resume=True)
                resumed.restore_wait_s = 0.05
                self.assertTrue(resumed.briefing)
                waiting = resumed.call("observe", {})
                self.assertFalse(waiting.get("isError"))
                self.assertIn("still being restored", waiting["content"][0]["text"])
                self.assertEqual(resumed.calls, len(BEFORE))  # the wait is not a call
                release.set()
                self.assertTrue(resumed.wait_restored(10))
                resumed.restore_wait_s = 10
                _play(resumed, AFTER)
                resumed.close()

            straight = Path(directory) / "straight"
            whole = GameTools(straight, seed=3)
            _play(whole, BEFORE + AFTER)
            whole.close()
            self.assertEqual(_state(run), _state(straight))

    def test_disconnecting_during_the_replay_keeps_the_cut_off_record(self):
        release = threading.Event()
        real = tools_module._replay

        def slow(*args, **kwargs):
            release.wait(10)
            return real(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            before = self._cut_game(run)
            with mock.patch.object(tools_module, "_replay", slow):
                resumed = GameTools(run, seed=3, resume=True)
                resumed.close()
                self.assertEqual((run / "record.json").read_bytes(), before)
                release.set()
                resumed.wait_restored(10)


if __name__ == "__main__":
    unittest.main()
