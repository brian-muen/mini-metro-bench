"""Decision-point samples exported from a v9 expert record (BC / DAgger input)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from harness.records.replay import _start
from rl.dataset import (
    DATASET_SCHEMA,
    build_samples,
    iter_atomic_samples,
    write_atomic_samples,
    write_samples,
)


def _record():
    env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-1", dt_ms=17))
    env.reset(seed=3)
    env.step({"type": "create_path", "stations": [0, 1], "loop": False})
    env.step({"type": "assign_locomotive", "path_index": 0})
    for _ in range(40):
        env.step({"type": "noop"}, dt_ms=100)
    env.step({"type": "create_path", "stations": [1, 2], "loop": False})
    for _ in range(10):
        env.step({"type": "noop"}, dt_ms=100)
    return env.record()


class TestExpertDataset(unittest.TestCase):
    def test_bc_wait_gap_skips_rejected_action_labels(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-1"))
        env.reset(seed=3)
        env.step({"type": "create_path", "stations": [0, 1]}, dt_ms=0)
        env.step({"type": "noop"}, dt_ms=1000)
        env.step({"type": "assign_locomotive", "path_index": 999}, dt_ms=0)
        env.step({"type": "noop"}, dt_ms=500)
        env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "samples.jsonl")
            write_atomic_samples(env.record(), path)
            with open(path) as stream:
                rows = [json.loads(line) for line in stream][1:]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["gap_ms"], 1500)

    def test_atomic_labels_see_changes_from_the_previous_action(self):
        samples = list(iter_atomic_samples(_record()))
        self.assertEqual(len(samples), 3)
        self.assertEqual(len(samples[0]["state"]["paths"]), 0)
        self.assertEqual(samples[1]["action"]["type"], "assign_locomotive")
        self.assertEqual(len(samples[1]["state"]["paths"]), 1)
        self.assertEqual(samples[1]["call_index"], 1)
        self.assertEqual(samples[0]["gap_ms"], 0)
        self.assertGreaterEqual(samples[1]["gap_ms"], 4000)

    def test_atomic_bc_file_excludes_rejected_actions_and_retains_provenance(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-1"))
        env.reset(seed=3)
        env.step({"type": "assign_locomotive", "path_index": 999}, dt_ms=0)
        env.step({"type": "create_path", "stations": [0, 1]}, dt_ms=0)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "samples.jsonl")
            stats = write_atomic_samples(
                env.record(),
                path,
                source="unit",
                provenance={"record_sha256": "digest", "split": "train"},
            )
            with open(path) as stream:
                rows = [json.loads(line) for line in stream]
        self.assertEqual(stats, {"samples": 1, "rejected_actions": 1})
        self.assertEqual(rows[0]["collection"], "expert_rollout")
        self.assertEqual(rows[0]["provenance"]["record_sha256"], "digest")
        self.assertEqual(rows[1]["call_index"], 1)
        self.assertEqual(rows[1]["action"]["type"], "create_path")
        self.assertTrue(rows[1]["accepted"])

    def test_one_sample_per_action_group_with_gap_and_replayable_index(self):
        record = _record()
        samples = build_samples(record)
        self.assertEqual(len(samples), 2)
        first, second = samples
        self.assertEqual(
            [a["action"]["type"] for a in first["actions"]],
            ["create_path", "assign_locomotive"],
        )
        self.assertTrue(all(a["ok"] for a in first["actions"]))
        self.assertEqual(first["call_index"], 0)
        self.assertEqual(second["call_index"], 42)
        self.assertEqual(first["time_ms"], 0)
        self.assertGreaterEqual(first["gap_ms"], 4000)
        self.assertGreaterEqual(second["gap_ms"], 1000)
        self.assertFalse(first["weekly_pending"])

    def test_state_is_the_state_before_the_actions_and_matches_a_prefix_replay(self):
        record = _record()
        second = build_samples(record)[1]
        env, _ = _start(record, None)
        for call in record.calls[: second["call_index"]]:
            observation = env.step(call.action, dt_ms=call.dt_ms)[0]
        self.assertEqual(second["time_ms"], observation["structured"]["time_ms"])
        self.assertEqual(len(second["state"]["paths"]), 1)

    def test_written_file_is_json_lines_with_header(self):
        record = _record()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "samples.jsonl")
            count = write_samples(record, path, source="unit")
            with open(path, encoding="utf-8") as handle:
                lines = [json.loads(line) for line in handle]
        self.assertEqual(count, 2)
        self.assertEqual(lines[0]["schema"], DATASET_SCHEMA)
        self.assertEqual(lines[0]["samples"], 2)
        self.assertEqual(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
