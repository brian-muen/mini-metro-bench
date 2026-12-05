"""BC training for the scored-edit policy: corpus loading, splits and checkpoints."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from scripts.export_dataset import main as export_main

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_run(root: Path, seed: int) -> None:
    run = root / f"seed{seed}"
    run.mkdir(parents=True)
    env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-6"))
    env.reset(seed=seed)
    for _ in range(200):
        env.step({"type": "noop"}, dt_ms=100)
    env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False}, dt_ms=0)
    env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
    for _ in range(30):
        env.step({"type": "noop"}, dt_ms=100)
    env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
    for _ in range(10):
        env.step({"type": "noop"}, dt_ms=100)
    env.save(run / "record.json")
    (run / "run.json").write_text(json.dumps({"backend": "test", "model": "m"}))
    (run / "summary.json").write_text(json.dumps({"termination": "test"}))


def _export(root: Path, seeds, name: str) -> Path:
    runs = root / f"runs-{name}"
    for seed in seeds:
        _make_run(runs, seed)
    out = root / name
    with contextlib.redirect_stdout(io.StringIO()):
        code = export_main(
            [
                str(runs),
                "--out",
                str(out),
                "--edit-actions",
                "--rules-preset",
                "mm-current-6",
            ]
        )
    assert code == 0, f"export exited {code}"
    return out


@unittest.skipUnless(HAS_TORCH, "torch is in requirements-rl-locked.txt")
class TestEditTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rl import training as edit_training

        cls.mod = edit_training
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.part_a = _export(root, (0, 8), "a")
        cls.part_b = _export(root, (9,), "b")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_splits_follow_seed_groups_across_combined_corpora(self):
        corpus = self.mod.load_corpus([self.part_a, self.part_b])
        self.assertEqual(corpus.runs, 3)
        self.assertEqual(corpus.rules_preset, "mm-current-6")
        for split in ("train", "validation", "test"):
            self.assertEqual(len(corpus.splits[split]), 4, split)
        seeds = {
            split: {s.sample_id.split(":")[0] for s in corpus.splits[split]}
            for split in corpus.splits
        }
        self.assertEqual(len(set().union(*seeds.values())), 3)

    def test_refuses_a_record_loaded_twice(self):
        with self.assertRaisesRegex(ValueError, "appears in both"):
            self.mod.load_corpus([self.part_a, self.part_a])

    def test_refuses_non_edit_and_changed_corpora(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            manifest = json.loads((self.part_a / "manifest.json").read_text())
            (folder / "manifest.json").write_text(
                json.dumps({**manifest, "edit_actions": False})
            )
            with self.assertRaisesRegex(ValueError, "--edit-actions"):
                self.mod.load_corpus([folder])
            (folder / "manifest.json").write_text(json.dumps(manifest))
            for entry in manifest["runs"]:
                text = (self.part_a / entry["file"]).read_text()
                (folder / entry["file"]).write_text(text + "\n")
            with self.assertRaisesRegex(ValueError, "samples_sha256"):
                self.mod.load_corpus([folder])

    def test_training_needs_a_validation_split(self):
        corpus = self.mod.load_corpus([self.part_b])
        corpus.splits["train"] = corpus.splits["test"]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "seed group 8"):
                self.mod.train(corpus, self.mod.TrainConfig(epochs=1), Path(directory))

    def test_training_writes_metrics_and_reloadable_checkpoints(self):
        corpus = self.mod.load_corpus([self.part_a])
        config = self.mod.TrainConfig(epochs=80, batch_size=4, hidden=32, layers=2)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("rl.tracking.log_metrics") as telemetry:
                result = self.mod.train(corpus, config, out, log=lambda line: None)
            self.assertEqual(
                [call.args[1] for call in telemetry.call_args_list], list(range(1, 81))
            )
            self.assertIn("validation", telemetry.call_args.args[0])
            lines = (out / "metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 80)
            best = result["best"]["validation"]
            self.assertGreater(best["top1"], 2 * best["uniform_top1"])
            last, _ = self.mod.load_policy(out / "last.pt")
            self.assertEqual(
                self.mod.evaluate(last, corpus.splits["train"])["top1"], 1.0
            )
            policy, meta = self.mod.load_policy(out / "best.pt")
            self.assertEqual(meta["corpus_digest"], corpus.digest)
            self.assertEqual(meta["config"], config)
            again = self.mod.evaluate(policy, corpus.splits["validation"])
            self.assertEqual(again["top1"], result["best"]["validation"]["top1"])
            self.assertLess(again["uniform_top1"], 0.2)

    def test_tracking_startup_failure_does_not_consume_output_folder(self):
        from scripts.train_bc import main

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with (
                patch(
                    "scripts.train_bc.tracking",
                    side_effect=ValueError("tracking unavailable"),
                ),
                contextlib.redirect_stderr(io.StringIO()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main([str(self.part_a), "--out", str(out)]), 2)
            self.assertFalse(out.exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            str(self.part_a),
                            "--out",
                            str(out),
                            "--epochs",
                            "1",
                            "--wandb-mode",
                            "disabled",
                        ]
                    ),
                    0,
                )

    def test_command_line_needs_a_fresh_output_folder(self):
        from scripts.train_bc import main

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                code = main(
                    [
                        str(self.part_a),
                        "--out",
                        str(out),
                        "--epochs",
                        "2",
                        "--wandb-mode",
                        "disabled",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("best epoch", printed.getvalue())
            self.assertEqual(
                json.loads((out / "run.json").read_text())["rules_preset"],
                "mm-current-6",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main([str(self.part_a), "--out", str(out)])

    def test_parallel_corpus_load_matches_serial(self):
        serial = self.mod.load_corpus([self.part_a, self.part_b], workers=1)
        with patch.object(self.mod, "_PARALLEL_LOAD_MIN_BYTES", 0):
            parallel = self.mod.load_corpus([self.part_a, self.part_b], workers=2)
        self.assertEqual(serial.digest, parallel.digest)
        for split in self.mod.SPLITS:
            self.assertEqual(
                [s.sample_id for s in serial.splits[split]],
                [s.sample_id for s in parallel.splits[split]],
            )
            self.assertEqual(
                [s.label for s in serial.splits[split]],
                [s.label for s in parallel.splits[split]],
            )

    def test_resolve_bc_device_and_cpu_checkpoints(self):
        import torch

        self.assertEqual(self.mod.resolve_bc_device("cpu"), torch.device("cpu"))
        with self.assertRaises(ValueError):
            self.mod.resolve_bc_device("tpu")
        device = self.mod.resolve_bc_device("auto")
        corpus = self.mod.load_corpus([self.part_a])
        config = self.mod.TrainConfig(epochs=2, batch_size=4, hidden=16, layers=1)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.mod.train(
                corpus, config, out, log=lambda _: None, device=str(device)
            )
            payload = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            self.assertTrue(
                all(t.device.type == "cpu" for t in payload["state_dict"].values())
            )

    def test_bc_search_knobs_cosine_dropout_ema_save_every_and_kind_weights(self):
        import torch

        from scripts.train_bc import main

        corpus = self.mod.load_corpus([self.part_a])
        config = self.mod.TrainConfig(
            epochs=4,
            batch_size=4,
            learning_rate=1e-3,
            hidden=16,
            layers=1,
            dropout=0.2,
            lr_schedule="cosine",
            warmup_epochs=1,
            min_lr_ratio=0.1,
            max_grad_norm=1.0,
            ema_decay=0.9,
        )
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            out.mkdir()
            self.mod.train(
                corpus, config, out, log=lambda _: None, save_every=2
            )
            for name in (
                "best.pt",
                "last.pt",
                "ema.pt",
                "ema_best.pt",
                "epoch-002.pt",
                "epoch-004.pt",
                "ema-epoch-002.pt",
                "ema-epoch-004.pt",
            ):
                self.assertTrue((out / name).exists(), f"missing {name}")
            rows = [
                json.loads(line)
                for line in (out / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(rows[0]["lr"], 1e-3, places=7)
            self.assertAlmostEqual(rows[-1]["lr"], 1e-4, places=7)
            self.assertIn("ema_validation", rows[-1])

            # Checkpoints stay state_dict compatible with dropout=0.0 EditPolicy
            # and deterministic in eval mode.
            ema_policy, _ = self.mod.load_policy(out / "ema.pt")
            plain = self.mod.EditPolicy(hidden=16, layers=1, dropout=0.0)
            plain.load_state_dict(ema_policy.state_dict())
            batch = self.mod.collate([corpus.splits["train"][0].graph])
            with torch.no_grad():
                a = ema_policy(batch)["logits"]
                b = ema_policy(batch)["logits"]
            self.assertTrue(torch.equal(a, b))

            cli_out = Path(directory) / "cli"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(
                    [
                        str(self.part_a),
                        "--out",
                        str(cli_out),
                        "--epochs",
                        "2",
                        "--hidden",
                        "16",
                        "--layers",
                        "1",
                        "--dropout",
                        "0.1",
                        "--lr-schedule",
                        "cosine",
                        "--ema-decay",
                        "0.95",
                        "--save-every",
                        "1",
                        "--kind-weights",
                        "wait=0.5,extend=2.0",
                        "--wandb-mode",
                        "disabled",
                    ]
                )
            self.assertEqual(code, 0)
            run_meta = json.loads((cli_out / "run.json").read_text())
            self.assertEqual(
                run_meta["sampling"]["kind_weights"], {"wait": 0.5, "extend": 2.0}
            )
            self.assertTrue((cli_out / "epoch-001.pt").exists())
            self.assertTrue((cli_out / "ema-epoch-002.pt").exists())

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(
                        [
                            str(self.part_a),
                            "--out",
                            str(Path(directory) / "bad"),
                            "--kind-weights",
                            "not_a_kind=0.5",
                        ]
                    )


if __name__ == "__main__":
    unittest.main()
