"""Expert records converted to edit labels, each decomposition checked by replay."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from rl import edit_dataset
from rl.edit_actions import Edit, enumerate_edits
from rl.edit_dataset import convert_record


def _record():
    env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-6"))
    env.reset(seed=5)
    for _ in range(200):  # the 4th station (S3) opens within 20 s
        env.step({"type": "noop"}, dt_ms=100)
    env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False}, dt_ms=0)
    env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
    for _ in range(30):
        env.step({"type": "noop"}, dt_ms=100)
    env.step({"type": "replace_path", "path_index": 0, "stations": [3, 0, 1, 2]})
    env.step({"type": "assign_locomotive", "path_index": 99}, dt_ms=0)  # rejected
    for _ in range(30):
        env.step({"type": "noop"}, dt_ms=100)
    env.step({"type": "create_path", "stations": [3, 2], "loop": False}, dt_ms=0)
    for _ in range(10):
        env.step({"type": "noop"}, dt_ms=100)
    return env.record()


class TestEditDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = _record()
        cls.rows, cls.stats = convert_record(cls.record)

    def test_every_accepted_action_converts(self):
        self.assertEqual(self.stats["converted_actions"], 4)
        self.assertEqual(self.stats["excluded_actions"], 0)
        self.assertEqual(
            [Edit.from_dict(row["edit"]) for row in self.rows],
            [
                Edit("create", station=0, other=1),
                Edit("extend", line=0, station=2, end="tail"),
                Edit("assign_locomotive", line=0),
                Edit("extend", line=0, station=3, end="head"),
                Edit("create", station=3, other=2),
            ],
        )

    def test_rows_see_the_previous_edit_and_carry_gaps(self):
        self.assertEqual(
            self.rows[1]["state"]["paths"][0]["station_ids"][-1], "stations:1"
        )
        self.assertEqual([row["edits_in_action"] for row in self.rows], [2, 2, 1, 1, 1])
        self.assertEqual(self.rows[0]["gap_ms"], 0)
        self.assertEqual(self.rows[1]["gap_ms"], 0)
        self.assertEqual(self.rows[2]["gap_ms"], 3000)
        final = int(self.record.final_state["time_ms"])
        self.assertEqual(self.rows[-1]["gap_ms"], final - self.rows[-1]["time_ms"])

    def test_labels_are_always_enumerated_candidates(self):
        for row in self.rows:
            with self.subTest(row=row["edit"]):
                self.assertIn(
                    Edit.from_dict(row["edit"]), enumerate_edits(row["state"])
                )

    def test_idle_harness_turns_become_wait_rows_at_the_expert_state(self):
        # The 20 s opening is four idle 5 s turns; then one turn acts at 20 s.
        turns = [{"sim_time_ms": t, "actions": []} for t in (5000, 10000, 15000)]
        turns.append({"sim_time_ms": 20000, "actions": []})
        turns.append({"sim_time_ms": 23000, "actions": [{"type": "create_path"}]})
        rows, stats = convert_record(self.record, turns)
        waits = [row for row in rows if row["edit"] == {"kind": "wait"}]
        self.assertEqual([row["time_ms"] for row in waits], [0, 5000, 10000, 15000])
        self.assertEqual({row["gap_ms"] for row in waits}, {5000})
        self.assertEqual(stats["wait_samples"], 4)
        self.assertEqual(stats["wait_turns_unmatched"], 0)
        for row in waits:
            self.assertIn(Edit.from_dict(row["edit"]), enumerate_edits(row["state"]))
        first_action = rows[len(waits)]
        self.assertEqual(first_action["edit"]["kind"], "create")

    def test_native_tool_logs_become_turns(self):
        from rl.edit_dataset import idle_turns, turns_from_tools

        calls = [
            {"name": "observe", "sim_time_ms": 0},
            {
                "name": "act",
                "arguments": {"actions": [{"type": "noop"}]},
                "sim_time_ms": 0,
            },
            {"name": "advance", "arguments": {"seconds": 30}, "sim_time_ms": 13334},
            {"name": "observe", "sim_time_ms": 13334},
            {"name": "advance", "arguments": {"seconds": 30}, "sim_time_ms": 43334},
            {"name": "act", "arguments": {"actions": []}, "sim_time_ms": 43334},
            {"name": "advance", "arguments": {"seconds": 5}, "sim_time_ms": 48334},
        ]
        turns = turns_from_tools(calls)
        self.assertEqual([t["sim_time_ms"] for t in turns], [13334, 43334, 48334])
        self.assertEqual(idle_turns(turns), [(13334, 43334), (43334, 48334)])

    def test_every_action_here_verifies_exactly(self):
        self.assertEqual({row["verification"] for row in self.rows}, {"exact"})

    def test_extra_replans_keep_the_network_and_later_labels_stay_exact(self):
        # Splitting create_path into create + extends re-plans waiting riders once
        # per edit, so travel plans and the RNG differ while the network matches.
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-6"))
        env.reset(seed=5)
        for _ in range(200):
            env.step({"type": "noop"}, dt_ms=100)
        env.step({"type": "create_path", "stations": [0, 1], "loop": False}, dt_ms=0)
        env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
        for _ in range(300):
            env.step({"type": "noop"}, dt_ms=100)
        env.step({"type": "create_path", "stations": [2, 1, 3, 4]}, dt_ms=0)
        env.step({"type": "assign_locomotive", "path_index": 1}, dt_ms=0)
        for _ in range(20):
            env.step({"type": "noop"}, dt_ms=100)
        rows, stats = convert_record(env.record())
        self.assertEqual((stats["exact_actions"], stats["network_actions"]), (3, 1))
        self.assertEqual(
            [(row["edit"]["kind"], row["verification"]) for row in rows],
            [
                ("create", "exact"),
                ("assign_locomotive", "exact"),
                ("create", "network"),
                ("extend", "network"),
                ("extend", "network"),
                ("assign_locomotive", "exact"),
            ],
        )

    def test_a_wrong_decomposition_is_excluded_and_later_labels_stay_exact(self):
        real = edit_dataset.decompose_action

        def wrong_head(action, before, after):
            edits = real(action, before, after)
            if action["type"] == "replace_path":
                return [Edit("extend", line=0, station=3, end="tail")]
            return edits

        with mock.patch.object(edit_dataset, "decompose_action", wrong_head):
            rows, stats = convert_record(self.record)
        self.assertEqual(
            stats["excluded_reasons"],
            {"replace_path: edit sequence built a different network": 1},
        )
        self.assertEqual(stats["converted_actions"], 3)
        self.assertEqual(rows[-1]["edit"], {"kind": "create", "station": 3, "other": 2})


if __name__ == "__main__":
    unittest.main()
