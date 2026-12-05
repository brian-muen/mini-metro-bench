"""Corpus admission and portable replay provenance for native BC demonstrations."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from harness.records.record import load_record
from harness.records.recorder import RecordingEnv
from harness.records.replay import _start, verify_record
from rl.dataset import indexed_state
from scripts.export_dataset import _export_run


def make_run(root, seed=8):
    run = root / f"seed{seed}"
    run.mkdir()
    env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-1"))
    env.reset(seed=seed)
    env.step({"type": "create_path", "stations": [0, 1]}, dt_ms=0)
    env.save(run / "record.json")
    (run / "run.json").write_text(
        json.dumps({"harness": "native-agent", "model": "test", "effort": "low"})
    )
    (run / "summary.json").write_text(
        json.dumps(
            {
                "wall_seconds": 1,
                "termination": "tool_budget",
                "game_over": False,
                "deliveries": 0,
            }
        )
    )
    return run


class TestCorpusExport(unittest.TestCase):
    def test_divergent_record_publishes_no_training_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = make_run(root)
            path = run / "record.json"
            document = json.loads(path.read_text())
            document["calls"][0]["action"]["stations"] = [0, 2]
            path.write_text(json.dumps(document))
            out = root / "out"
            out.mkdir()
            entry = _export_run(run, out, atomic_actions=True)
            self.assertIn("DIVERGED", entry["skipped"])
            self.assertEqual(list(out.iterdir()), [])

    def test_replay_observer_cannot_mutate_the_verified_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            record = load_record(make_run(Path(directory)) / "record.json")
            observed = []

            def observe(index, call, before, after):
                observed.append(
                    (
                        index,
                        len(before["structured"]["paths"]),
                        len(after["structured"]["paths"]),
                    )
                )
                before["structured"].clear()
                after["structured"].clear()

            result = verify_record(record, on_action=observe)
            self.assertTrue(result.ok)
            self.assertEqual(observed, [(0, 0, 1)])

    def test_live_and_capped_runs_are_not_admitted_as_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = make_run(root)
            out = root / "out"
            out.mkdir()
            self.assertIn(
                "capped", _export_run(run, out, completed_only=True)["skipped"]
            )
            (run / "summary.json").write_text(json.dumps({"termination": None}))
            self.assertIn("still running", _export_run(run, out)["skipped"])
            self.assertEqual(list(out.iterdir()), [])

    def test_atomic_export_bundles_replay_and_seed_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = make_run(root)
            out = root / "out"
            out.mkdir()
            entry = _export_run(run, out, atomic_actions=True)
            self.assertEqual(entry["provenance"]["split"], "validation")
            self.assertTrue(
                verify_record(load_record(out / entry["provenance"]["record_path"])).ok
            )
            with (out / entry["file"]).open() as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual(
                rows[0]["provenance"]["record_sha256"],
                entry["provenance"]["record_sha256"],
            )
            self.assertEqual(
                rows[1]["sample_id"], entry["provenance"]["record_sha256"] + ":0"
            )

    def test_edit_export_writes_replay_checked_edit_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = make_run(root)
            out = root / "out"
            out.mkdir()
            entry = _export_run(run, out, edit_actions=True)
            self.assertEqual(entry["converted_actions"], 1)
            self.assertEqual(entry["excluded_actions"], 0)
            with (out / entry["file"]).open() as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual(rows[0]["schema"], "mini-metro-expert-edits-v5")
            self.assertEqual(
                rows[1]["edit"], {"kind": "create", "station": 0, "other": 1}
            )
            self.assertEqual(
                rows[1]["sample_id"], entry["provenance"]["record_sha256"] + ":0:0"
            )

    def test_graph_identity_is_stable_across_fresh_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            record = load_record(make_run(Path(directory)) / "record.json")
            first, obs1 = _start(record, None)
            second, obs2 = _start(record, None)
            self.assertNotEqual(
                obs1["structured"]["stations"][0]["id"],
                obs2["structured"]["stations"][0]["id"],
            )
            self.assertEqual(
                indexed_state(obs1["structured"]), indexed_state(obs2["structured"])
            )
