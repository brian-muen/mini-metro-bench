"""The agent's state text says where each train is, in the terms move_locomotive takes.

A running train reads ``on hop H (Sa-Sb) at X, heading to Sc``: H and X are the
``to_hop_index`` and ``at`` a drop at that spot would use, and Sc is the station it
reaches next. A stopped train reads ``stopped at Sa, N riders, next Sc``.
"""

import os
import re
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from harness.prompt import describe_state

RUNNING = re.compile(
    r"train (\d+) running, (\d+) riders, on hop (\d+) \(S(\d+)-S(\d+)\) at ([\d.]+), heading to S(\d+)"
)
STOPPED = re.compile(r"train (\d+) stopped at S(\d+), (\d+) riders, next S(\d+)")
# The r3-b family of pi harnesses parses trains with this pattern (autopilot.ts parseState).
AUTOPILOT = re.compile(
    r"train (\d+) (running, (\d+) riders|stopped at S(\d+)|moving to another spot|[a-z][^,]*)"
)


def game(stations, loop=False):
    env = MiniMetroEnv(rules_preset="mini-metro-env", dt_ms=16)
    env.reset(seed=4)
    action = {"type": "create_path", "stations": stations, "loop": loop}
    assert env.step(action, dt_ms=0)[3]["action_ok"]
    return env


def line_text(env, index=0):
    text = describe_state(env.mediator, env.observe())
    return next(
        line for line in text.splitlines() if line.startswith(f"L{index}: stations")
    )


def run_until(env, pattern, condition, limit_s=60):
    for _ in range(int(limit_s * 1000 / 16)):
        env.step_noop(16)
        for match in pattern.finditer(line_text(env)):
            if condition(match):
                return match
    raise AssertionError(f"no train matched {pattern.pattern} within {limit_s} s")


class TestRunningTrains(unittest.TestCase):
    def test_a_train_leaving_the_first_station_names_its_hop_progress_and_next_stop(
        self,
    ):
        env = game([0, 1, 2])
        first = run_until(env, RUNNING, lambda m: 0.1 < float(m[6]) < 0.5)
        self.assertEqual(first.group(3, 4, 5, 7), ("0", "0", "1", "1"))
        later = run_until(env, RUNNING, lambda m: float(m[6]) > float(first[6]) + 0.1)
        self.assertEqual(later[3], "0", "still on hop 0, further along")

    def test_a_train_coming_back_from_the_line_end_heads_to_the_earlier_station(self):
        env = game([0, 1, 2])
        back = run_until(env, RUNNING, lambda m: m[3] == "1" and m[7] == "1")
        self.assertEqual(back.group(4, 5), ("1", "2"), "hop 1 still runs S1-S2")
        self.assertGreater(float(back[6]), 0.5, "it has only just left S2")

    def test_on_a_loop_the_closing_hop_runs_from_the_last_station_to_the_first(self):
        env = game([0, 1, 2], loop=True)
        closing = run_until(env, RUNNING, lambda m: m[3] == "2", limit_s=90)
        self.assertEqual(closing.group(4, 5, 7), ("2", "0", "0"))

    def test_what_the_text_reports_is_the_drop_point_to_send(self):
        env = game([0, 1, 2])
        drop = {
            "type": "assign_locomotive",
            "path_index": 0,
            "to_hop_index": 1,
            "at": 0.3,
        }
        self.assertTrue(env.step(drop, dt_ms=0)[3]["action_ok"])
        placed = [m for m in RUNNING.finditer(line_text(env)) if m[3] == "1"]
        self.assertEqual(len(placed), 1, line_text(env))
        self.assertAlmostEqual(float(placed[0][6]), 0.3, delta=0.02)


class TestStoppedTrains(unittest.TestCase):
    def test_a_train_stopped_mid_line_names_the_station_after_it(self):
        env = game([0, 1, 2])
        stop = run_until(env, STOPPED, lambda m: m[2] == "1")
        self.assertEqual(stop[4], "2")

    def test_a_train_stopped_at_the_line_end_turns_back(self):
        env = game([0, 1, 2])
        stop = run_until(env, STOPPED, lambda m: m[2] == "2")
        self.assertEqual(stop[4], "1")


class TestHarnessParsers(unittest.TestCase):
    def test_the_autopilot_pattern_still_reads_every_train_and_its_riders(self):
        env = game([0, 1, 2])
        env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
        run_until(env, RUNNING, lambda m: True)
        text = line_text(env).split("carriages", 1)[1]
        found = [
            (m[1], m[2].split(",")[0].split(" ")[0]) for m in AUTOPILOT.finditer(text)
        ]
        self.assertEqual([index for index, _ in found], ["0", "1"], text)
        self.assertTrue(all(kind in ("running", "stopped") for _, kind in found), found)
        self.assertNotIn(
            "train", re.sub(r"train \d+ ", "", text), "no stray 'train' word"
        )


if __name__ == "__main__":
    unittest.main()
