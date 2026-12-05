"""The harness registry: every harness folder is described, its lineage resolves, and it can be played."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from meta.registry import (  # noqa: E402
    load_harnesses,
    render,
    resolve_harness,
)


def _write(folder: Path, meta: dict, files: dict[str, str] | None = None) -> None:
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(meta))
    for name, text in (files or {}).items():
        (folder / name).write_text(text)


class TestRepoHarnesses(unittest.TestCase):
    def test_every_harness_folder_is_registered_with_a_resolvable_parent(self):
        harnesses = load_harnesses()
        self.assertIn("base", harnesses)
        self.assertIsNone(harnesses["base"].parent)
        for group in ("seeds", "evolved"):
            for folder in (ROOT / "meta/variants" / group).iterdir():
                if folder.is_dir() and folder.name != "__pycache__":
                    self.assertIn(folder.name, harnesses, f"{folder} has no meta.json")

    def test_a_registered_harness_becomes_a_variant_any_provider_can_play(self):
        r3b = resolve_harness("r3-b").variant()
        self.assertEqual(r3b.id, "r3-b")
        self.assertIn("step", r3b.prompt)
        self.assertEqual([p.name for p in r3b.extensions], ["autopilot.ts"])
        self.assertEqual(r3b.extra_tools, ("step", "send_train"))
        base = resolve_harness("base").variant()
        self.assertIsNone(base.prompt, "base plays the built-in prompt")
        self.assertEqual((base.extensions, base.extra_tools), ((), ()))

    def test_runs_are_filed_by_variant_provider_model_split_and_seed(self):
        from scripts.play_agent import run_folder

        self.assertEqual(
            run_folder("r3-b", "pi", "luna", "low", 4).parts[-3:],
            ("r3-b@pi-luna-low", "heldout", "seed4"),
        )

    def test_unknown_harness_names_the_known_ones(self):
        with self.assertRaisesRegex(
            ValueError, "unknown harness 'nope'; known: .*r3-b"
        ):
            resolve_harness("nope")


class TestValidation(unittest.TestCase):
    def test_missing_parent_duplicate_id_and_missing_tools_are_refused(self):
        cases = {
            "parent 'ghost'": [
                ("a/x", {"parent": "ghost", "origin": "manual", "summary": "s"}, None)
            ],
            "used by both": [
                ("a/x", {"parent": None, "origin": "manual", "summary": "s"}, None),
                ("b/x", {"parent": None, "origin": "manual", "summary": "s"}, None),
            ],
            "no tools.txt": [
                (
                    "a/x",
                    {"parent": None, "origin": "manual", "summary": "s"},
                    {"e.ts": ""},
                )
            ],
            "non-empty 'summary'": [
                ("a/x", {"parent": None, "origin": "manual"}, None)
            ],
        }
        for message, folders in cases.items():
            with self.subTest(message), tempfile.TemporaryDirectory() as tmp:
                for rel, meta, files in folders:
                    _write(Path(tmp) / rel, meta, files)
                with self.assertRaisesRegex(ValueError, message):
                    load_harnesses(Path(tmp))


class TestRender(unittest.TestCase):
    def test_lineage_nests_children_and_results_are_grouped_by_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(
                Path(tmp) / "base",
                {"parent": None, "origin": "builtin", "summary": "plain"},
            )
            _write(
                Path(tmp) / "manual/kid",
                {
                    "parent": "base",
                    "origin": "manual",
                    "summary": "child",
                    "changes": ["one idea"],
                },
            )
            harnesses = load_harnesses(Path(tmp))
            rows = [
                {
                    "harness": "kid",
                    "model": "m",
                    "thinking": "medium",
                    "split": "heldout",
                    "seed": 4,
                    "deliveries": 1000,
                    "status": "game over",
                    "cost_usd": 1.5,
                },
                {
                    "harness": "kid",
                    "model": "m",
                    "thinking": "medium",
                    "split": "heldout",
                    "seed": 5,
                    "deliveries": 2000,
                    "status": "game over",
                    "cost_usd": 0.5,
                },
                {
                    "harness": "kid",
                    "model": "m",
                    "thinking": "medium",
                    "split": "heldout",
                    "seed": 6,
                    "deliveries": 10,
                    "status": "running",
                    "cost_usd": 0.0,
                },
            ]
            text = render(harnesses, rows, Path(tmp) / "results")
        self.assertIn("- **base** (builtin): plain\n  - **kid** (manual): child", text)
        self.assertIn("- one idea", text)
        self.assertIn(
            "| kid | m | medium | 1 | 4: 1000, 5: 2000, 6: 10 (running) | 1500 | $2.00 |",
            text,
        )


class TestObservationVersions(unittest.TestCase):
    def test_runs_under_different_observations_are_never_averaged_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(
                Path(tmp) / "h", {"parent": None, "origin": "manual", "summary": "s"}
            )
            harnesses = load_harnesses(Path(tmp))
            common = {
                "harness": "h",
                "model": "m",
                "thinking": "low",
                "split": "heldout",
                "status": "game over",
                "cost_usd": 0.0,
            }
            rows = [
                {
                    **common,
                    "seed": 4,
                    "deliveries": 100,
                },  # no observation recorded: version 1
                {**common, "seed": 4, "deliveries": 900, "observation": 2},
            ]
            text = render(harnesses, rows, Path(tmp) / "results")
        self.assertIn("| h | m | low | 1 | 4: 100 | 100 |", text)
        self.assertIn("| h | m | low | 2 | 4: 900 | 900 |", text)


if __name__ == "__main__":
    unittest.main()
