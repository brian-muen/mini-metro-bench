"""Controlled recovery sampling and final-only BC validation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rl import training
from tests.rl.test_edit_training import _export


class TestBCSampling(unittest.TestCase):
    def test_weighted_batches_keep_budget_and_seed(self):
        samples = list(range(6))

        def order(weights):
            with patch.object(training, "collate", side_effect=lambda graphs: graphs):
                from types import SimpleNamespace

                rows = [SimpleNamespace(graph=i, label=0, gap=0) for i in samples]
                return [
                    s.graph
                    for *_, chunk in training._batches(
                        rows, 2, torch.Generator().manual_seed(7), weights
                    )
                    for s in chunk
                ]

        self.assertEqual(order([1, 1, 1, 1, 1, 10000]), [5] * 6)
        self.assertEqual(order([1] * 6), order([1] * 6))

    def test_final_only_evaluates_once_and_logs_each_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = training.load_corpus([_export(root, (0, 8), "data")])
            out = root / "run"
            out.mkdir()
            with (
                patch.object(training, "evaluate", wraps=training.evaluate) as evaluate,
                patch("rl.tracking.log_metrics") as telemetry,
            ):
                result = training.train(
                    corpus,
                    training.TrainConfig(epochs=3, hidden=8, layers=1),
                    out,
                    log=lambda _: None,
                    final_validation_only=True,
                )
            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual(len(telemetry.call_args_list), 3)
            rows = [
                json.loads(line)
                for line in (out / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertNotIn("validation", rows[0])
            self.assertIn("validation", rows[-1])
            self.assertEqual(result["best"]["epoch"], 3)
            self.assertEqual(
                (out / "best.pt").read_bytes(), (out / "last.pt").read_bytes()
            )

    def test_cli_tracks_sampling_and_does_not_repeat_final_validation(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from scripts.train_bc import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = _export(root, (0, 8), "data")
            corpus = training.load_corpus([data])
            weights = root / "weights.json"
            weights.write_text(json.dumps({corpus.splits["train"][0].sample_id: 2}))
            with (
                patch.object(training, "evaluate", wraps=training.evaluate) as evaluate,
                redirect_stdout(StringIO()),
            ):
                code = main(
                    [
                        str(data),
                        "--out",
                        str(root / "run"),
                        "--epochs",
                        "2",
                        "--final-validation-only",
                        "--sampling-weights",
                        str(weights),
                        "--wandb-mode",
                        "disabled",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(evaluate.call_count, 1)
            settings = json.loads((root / "run" / "run.json").read_text())["sampling"]
            self.assertEqual(settings["weighted_samples"], 1)
            self.assertTrue(settings["final_validation_only"])
            self.assertEqual(len(settings["weights_sha256"]), 64)

    def test_cli_rejects_held_out_weight_ids_before_creating_run(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from scripts.train_bc import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = _export(root, (0, 8), "data")
            corpus = training.load_corpus([data])
            weights = root / "weights.json"
            weights.write_text(
                json.dumps({corpus.splits["validation"][0].sample_id: 2})
            )
            with redirect_stderr(StringIO()) as errors:
                code = main(
                    [
                        str(data),
                        "--out",
                        str(root / "run"),
                        "--sampling-weights",
                        str(weights),
                        "--wandb-mode",
                        "disabled",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("training split", errors.getvalue())
            self.assertFalse((root / "run").exists())

    def test_bad_weights_fail_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = training.load_corpus([_export(root, (0, 8), "data")])
            for weights in ([1], [0] * 4, [float("nan")] * 4, [-1] * 4):
                with self.assertRaisesRegex(ValueError, "sampling weights"):
                    training.train(
                        corpus,
                        training.TrainConfig(epochs=1),
                        root,
                        sampling_weights=weights,
                    )
