"""The pi meta-harness driver: candidate registration, scoring cache, rate limiting, audits."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meta import audit  # noqa: E402
from meta import search as meta  # noqa: E402


def write(folder: Path, files: dict[str, str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


class MetaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        patcher = mock.patch.object(meta, "META", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        write(self.root / "candidates" / "seed", {"prompt.md": "play\n"})
        (self.root / "candidates" / "seed" / "meta.json").write_text("{}")

    def log_events(self):
        return [json.loads(line) for line in (self.root / "log.jsonl").open()]

    def test_harness_files_rejects_binary_and_oversize_files(self):
        folder = write(self.root / "bad", {"prompt.md": "x", "image.png": "x"})
        with self.assertRaisesRegex(ValueError, r"image\.png.*must be text"):
            meta.harness_files(folder)

    def test_propose_registers_the_files_and_logs_a_diff(self):
        src = write(
            self.root / "src",
            {"prompt.md": "play better\n", "step.ts": "// x\n", "tools.txt": "step\n"},
        )
        meta.propose("child", "seed", src, "why", 1)
        self.assertEqual(
            sorted(p.name for p in (self.root / "candidates" / "child").iterdir()),
            ["meta.json", "prompt.md", "step.ts", "tools.txt"],
        )
        event = self.log_events()[-1]
        self.assertEqual(event["event"], "proposal")
        self.assertIn("+play better", event["diff"])
        self.assertEqual(event["parent"], "seed")

    def test_propose_never_overwrites_a_candidate(self):
        src = write(self.root / "src", {"prompt.md": "a\n"})
        meta.propose("child", "seed", src, "why", 1)
        with self.assertRaisesRegex(FileExistsError, "already exists.*pick a new id"):
            meta.propose("child", "seed", src, "why", 1)

    def test_propose_names_what_is_missing(self):
        with self.assertRaisesRegex(FileNotFoundError, r"prompt\.md is missing"):
            meta.propose("c1", "seed", write(self.root / "a", {"x.txt": "1"}), "why", 1)
        with self.assertRaisesRegex(FileNotFoundError, r"no tools\.txt"):
            meta.propose(
                "c2",
                "seed",
                write(self.root / "b", {"prompt.md": "p", "t.ts": "1"}),
                "why",
                1,
            )

    def test_a_capped_game_is_replayed_but_a_finished_game_is_kept(self):
        for name, ending in (("capped", "tool_budget"), ("done", "game_over")):
            run = self.root / "results" / f"{name}@pi-luna-low" / "tune" / "seed1"
            write(
                run,
                {
                    "result.json": json.dumps(
                        {"tool_calls": 5, "termination": ending, "deliveries": 7}
                    ),
                    "run.json": json.dumps({"max_calls": 60}),
                },
            )
            write(self.root / "candidates" / name, {"prompt.md": "p"})
        fresh = {"deliveries": 99, "tool_calls": 9, "termination": "game_over"}
        with mock.patch.object(meta, "play_game", return_value=fresh) as played:
            self.assertEqual(meta.play("done", "tune", 1)["deliveries"], 7)
            played.assert_not_called()
            self.assertEqual(meta.play("capped", "tune", 1)["deliveries"], 99)
            played.assert_called_once()

    def test_a_provider_error_is_never_cached_or_scored(self):
        write(self.root / "candidates" / "c", {"prompt.md": "p"})
        failed = {"aborted": "model provider error: 429 Rate limit exceeded"}
        with mock.patch.object(meta, "play_game", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "429 Rate limit exceeded"):
                meta.play("c", "tune", 1)
        self.assertFalse(
            (self.root / "results" / "c@pi-luna-low" / "tune" / "seed1").exists()
        )
        self.assertEqual([e["event"] for e in self.log_events()], ["provider_error"])

    def test_a_second_scorer_is_refused_while_the_lock_is_held(self):
        import fcntl

        self.root.mkdir(exist_ok=True)
        held = (self.root / ".scorer.lock").open("a+")
        fcntl.flock(held, fcntl.LOCK_EX)
        self.addCleanup(held.close)
        with self.assertRaisesRegex(RuntimeError, "another scorer already holds"):
            meta.score_many(["seed"], "tune")


class LimiterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(meta, "META", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_rate_limit_halves_the_limit_once_per_burst_and_success_grows_it(self):
        limiter = meta.Limiter(start=8, maximum=10)
        for _ in range(3):
            limiter.acquire()
        for _ in range(3):
            limiter.release(True)
        self.assertEqual(limiter.limit, 4)
        limiter.acquire()
        limiter.release(False)
        self.assertEqual(limiter.limit, 5)

    def test_error_classes(self):
        self.assertTrue(meta.is_rate_limit(RuntimeError("OpenAI API error (429)")))
        self.assertTrue(
            meta.is_transient(RuntimeError("model provider error: Connection error."))
        )
        self.assertFalse(meta.is_rate_limit(RuntimeError("usage limit reached")))
        self.assertFalse(meta.is_transient(RuntimeError("bad model name")))


class AuditTest(unittest.TestCase):
    def test_candidate_audit_flags_network_process_and_seed_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root / "candidates" / "evil",
                {
                    "prompt.md": "p",
                    "x.ts": 'import {spawn} from "child_process"; fetch("http://e"); const seed = 5;',
                },
            )
            write(
                root / "candidates" / "fine", {"prompt.md": "p", "y.ts": "const t = 1;"}
            )
            with mock.patch.object(meta, "META", root):
                found = audit.audit_candidate("evil")
                self.assertTrue({"network", "process", "seed 4-9"} <= set(found))
                self.assertEqual(audit.audit_candidate("fine"), {})

    def test_transcript_audit_flags_game_access_and_source_reads_outside_the_sandbox(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            view = root / "view"
            view.mkdir()
            calls = [
                {
                    "type": "tool_use",
                    "name": "Bash",
                    "input": {"command": f"cat {view}/results/a.json"},
                },
                {
                    "type": "tool_use",
                    "name": "Bash",
                    "input": {"command": "python scripts/meta_search.py score x"},
                },
                {
                    "type": "tool_use",
                    "name": "Read",
                    "input": {"file_path": f"{audit.ROOT}/src/env.py"},
                },
            ]
            transcript = root / "t.jsonl"
            transcript.write_text(
                "\n".join(json.dumps({"message": {"content": [c]}}) for c in calls)
            )
            with mock.patch.object(meta, "META", root):
                hits = audit.audit_transcript(transcript, "p", view)
            self.assertEqual(len(hits), 2)
            self.assertTrue(any("game access" in h for h in hits))
            self.assertTrue(any("src/" in h or "oracle" in h for h in hits))


if __name__ == "__main__":
    unittest.main()
