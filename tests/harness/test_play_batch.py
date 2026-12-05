"""The batch runner (``scripts/play_batch.py``): finished games are kept, games cut off by a
usage limit are replayed from scratch after a wait, and a game still being written is never
deleted."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from scripts.play_batch import is_limit, play_seed

DONE = {"termination": "game_over", "aborted": None, "deliveries": 500}
LIMIT = {
    "aborted": "model provider error: You've hit your usage limit. Try again at 4:43 AM."
}
BROKEN = {"aborted": "codex exited with code 2; inspect agent.stderr.log"}


class Recorder:
    """A stand-in for one game: returns the queued results in order, writing each to the
    run folder the way ``play_game`` does. A queued ``_calls`` is how many game calls the
    attempt made before it stopped (written to summary.json, with a record)."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0
        self.resumes: list[bool] = []

    def __call__(self, run: Path, resume: bool = False) -> dict:
        self.calls += 1
        self.resumes.append(resume)
        if resume:
            assert run.exists(), "a resume continues the folder it was cut off in"
        else:
            run.mkdir(parents=True)  # play_game refuses an existing folder
        result = dict(self.results.pop(0))
        calls = result.pop("_calls", None)
        if calls is not None:
            (run / "record.json").write_text("{}")
            (run / "summary.json").write_text(json.dumps({"tool_calls": calls}))
        (run / "result.json").write_text(json.dumps(result))
        return result


def _seed(run, play, max_failures=3, can_resume=False):
    events = []
    outcome = play_seed(
        run,
        play,
        limit_wait_s=0,
        failure_wait_s=0,
        max_failures=max_failures,
        log=lambda **event: events.append(event),
        sleep=lambda seconds: None,
        can_resume=can_resume,
    )
    return outcome, events


class PlaySeedTest(unittest.TestCase):
    def test_a_finished_game_is_kept_and_not_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            run.mkdir()
            (run / "result.json").write_text(json.dumps(DONE))
            play = Recorder()
            outcome, _ = _seed(run, play)
        self.assertEqual(play.calls, 0)
        self.assertEqual(outcome["deliveries"], 500)

    def test_a_game_cut_off_by_a_limit_is_replayed_from_scratch(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            play = Recorder(LIMIT, DONE)
            outcome, events = _seed(run, play)
            self.assertEqual(json.loads((run / "result.json").read_text()), DONE)
        self.assertEqual(play.calls, 2)
        self.assertEqual(outcome, DONE)
        self.assertEqual(
            [e["event"] for e in events],
            ["start", "limit", "kept_partial", "start", "done"],
        )

    def test_limits_never_use_up_the_failure_allowance(self):
        with tempfile.TemporaryDirectory() as directory:
            play = Recorder(LIMIT, LIMIT, LIMIT, DONE)
            outcome, _ = _seed(Path(directory) / "seed10", play, max_failures=1)
        self.assertEqual(outcome, DONE)

    def test_other_failures_give_up_after_the_allowance(self):
        with tempfile.TemporaryDirectory() as directory:
            play = Recorder(BROKEN, BROKEN)
            outcome, events = _seed(Path(directory) / "seed10", play, max_failures=2)
        self.assertIsNone(outcome)
        self.assertEqual(events[-1]["event"], "gave_up")
        self.assertIn("exited with code 2", events[-1]["why"])

    def test_a_game_still_being_written_elsewhere_is_left_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            run.mkdir()
            (run / "tools.jsonl").write_text("{}\n")  # fresh, and no result.json yet
            play = Recorder(DONE)
            outcome, events = _seed(run, play)
            self.assertTrue((run / "tools.jsonl").exists())
        self.assertIsNone(outcome)
        self.assertEqual(play.calls, 0)
        self.assertEqual(events[-1]["event"], "in_progress")

    def test_a_stale_partial_game_is_cleared_and_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            run.mkdir()
            old = run / "tools.jsonl"
            old.write_text("{}\n")
            hour_ago = time.time() - 3600
            os.utime(old, (hour_ago, hour_ago))
            play = Recorder(DONE)
            outcome, _ = _seed(run, play)
        self.assertEqual(outcome, DONE)


class ResumeTest(unittest.TestCase):
    """With a provider that keeps its session (pi), a usage limit no longer costs the game."""

    def test_a_started_game_cut_off_by_a_limit_is_resumed_in_its_own_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            play = Recorder({**LIMIT, "_calls": 12}, DONE)
            outcome, events = _seed(run, play, can_resume=True)
            siblings = sorted(p.name for p in Path(directory).iterdir())
        self.assertEqual(outcome, DONE)
        self.assertEqual(play.resumes, [False, True])
        self.assertEqual(
            [e["event"] for e in events], ["start", "limit", "resume", "done"]
        )
        self.assertEqual(siblings, ["seed10"])  # nothing moved aside

    def test_a_game_cut_off_before_its_first_call_starts_over(self):
        with tempfile.TemporaryDirectory() as directory:
            play = Recorder({**LIMIT, "_calls": 0}, DONE)
            _, events = _seed(Path(directory) / "seed10", play, can_resume=True)
        self.assertEqual(play.resumes, [False, False])
        self.assertIn("kept_partial", [e["event"] for e in events])

    def test_a_game_an_earlier_batch_left_cut_off_is_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            run.mkdir()
            (run / "record.json").write_text("{}")
            (run / "summary.json").write_text(json.dumps({"tool_calls": 30}))
            (run / "result.json").write_text(json.dumps(LIMIT))
            play = Recorder(DONE)
            outcome, _ = _seed(run, play, can_resume=True)
        self.assertEqual(outcome, DONE)
        self.assertEqual(play.resumes, [True])

    def test_a_provider_without_a_session_still_starts_over(self):
        with tempfile.TemporaryDirectory() as directory:
            play = Recorder({**LIMIT, "_calls": 12}, DONE)
            _seed(Path(directory) / "seed10", play, can_resume=False)
        self.assertEqual(play.resumes, [False, False])


class LimitTextTest(unittest.TestCase):
    def test_each_cli_s_limit_messages_count_as_limits(self):
        for text in (
            "You've hit your usage limit. Try again at 4:43 AM.",  # Codex
            "Claude AI usage limit reached|1764300000",  # Claude Code
            "5-hour limit reached ∙ resets 3pm",  # Claude Code
            "429 Too Many Requests",
            "rate_limit_error",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_limit(text))

    def test_a_crash_is_not_a_limit(self):
        self.assertFalse(is_limit("codex exited with code 2; inspect agent.stderr.log"))
        self.assertFalse(is_limit(None))


if __name__ == "__main__":
    unittest.main()
