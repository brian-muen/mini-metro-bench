"""Timing supervision distinguishes observed expert choices from adapter defaults."""

import importlib.util
import json
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is in requirements-rl-locked.txt")
class TestTimingSupervision(unittest.TestCase):
    def setUp(self):
        import torch

        from rl import graph, model, training
        from rl.edit_dataset import EDIT_DATASET_SCHEMA, convert_record
        from tests.rl.test_edit_dataset import _record

        self.torch, self.model, self.training = torch, model, training
        rows, _ = convert_record(_record())
        self.row = rows[0]
        self.header = {"schema": EDIT_DATASET_SCHEMA}
        self.graph = graph.build_graph(self.row["state"])

    def sample(self, **fields):
        data = "\n".join(
            json.dumps(r)
            for r in (self.header, {**self.row, "sample_id": "test:0", **fields})
        )
        return self.training._samples(data.encode(), Path("timing.jsonl"), False)[0]

    def test_legacy_relabels_keep_edits_but_mask_default_timing(self):
        sample = self.sample(verification="relabel", gap_ms=5000)
        self.assertEqual(sample.gap, -100)
        self.assertEqual(sample.kind, self.row["edit"]["kind"])

    def test_explicit_expert_and_recorded_timing_remain_supervised(self):
        self.assertEqual(
            self.sample(verification="relabel", gap_source="expert", gap_ms=20000).gap,
            5,
        )
        self.assertGreaterEqual(self.sample(verification="exact", gap_ms=5000).gap, 0)

    def test_invalid_explicit_duration_is_not_rounded_into_a_valid_choice(self):
        for duration in (30000, True, -1, 5000.0):
            with (
                self.subTest(duration=duration),
                self.assertRaisesRegex(ValueError, "duration"),
            ):
                self.sample(
                    verification="relabel", gap_source="expert", gap_ms=duration
                )

    def test_inferred_timing_keeps_edits_but_is_never_supervised(self):
        # A game logged without its tool calls has its wait times reconstructed, not observed.
        sample = self.sample(verification="exact", gap_source="inferred", gap_ms=5000)
        self.assertEqual(sample.gap, -100)
        self.assertEqual(sample.kind, self.row["edit"]["kind"])

    def test_unknown_timing_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "gap_source"):
            self.sample(verification="relabel", gap_source="guess", gap_ms=5000)

    def test_all_masked_batch_learns_edits_without_timing_gradients(self):
        t = self.torch
        policy = self.model.EditPolicy(hidden=16, layers=1)
        batch = self.model.collate([self.graph])
        labels = t.tensor([self.model.label_index(self.graph, self.row["edit"])])
        losses = self.model.bc_loss(policy, batch, labels, t.tensor([-100]))
        self.assertTrue(t.isfinite(losses["loss"]))
        self.assertEqual(float(losses["gap"]), 0)
        losses["loss"].backward()
        self.assertGreater(
            sum(float(p.grad.abs().sum()) for p in policy.score_main.parameters()), 0
        )
        self.assertTrue(
            all(p.grad is None or not p.grad.any() for p in policy.gap.parameters())
        )

    def test_mixed_batch_gap_loss_uses_only_observed_labels(self):
        t = self.torch
        policy = self.model.EditPolicy(hidden=16, layers=1)
        batch = self.model.collate([self.graph, self.graph])
        label = self.model.label_index(self.graph, self.row["edit"])
        losses = self.model.bc_loss(
            policy, batch, t.tensor([label, label]), t.tensor([3, -100])
        )
        output = policy(batch)
        expected = t.nn.functional.cross_entropy(
            policy.gap_logits(output, batch, batch.candidate_offset + label)[:1],
            t.tensor([3]),
        )
        self.assertTrue(t.allclose(losses["gap"], expected))

    def test_gap_accuracy_excludes_unobserved_rows(self):
        policy = self.model.EditPolicy(hidden=16, layers=1)
        rows = [self.sample(verification="relabel"), self.sample(verification="exact")]
        metrics = self.training.evaluate(policy, rows)
        self.assertEqual(metrics["gap_samples"], 1)
        masked = self.training.evaluate(policy, rows[:1])
        self.assertEqual(masked["gap_samples"], 0)
        self.assertIsNone(masked["gap_accuracy"])

    def test_training_reports_unavailable_accuracy_for_masked_validation(self):
        import tempfile

        sample = self.sample(verification="relabel")
        corpus = self.training.Corpus(
            {"train": [sample], "validation": [sample], "test": []},
            "mm-current-6",
            "test",
            1,
        )
        logs = []
        with tempfile.TemporaryDirectory() as directory:
            self.training.train(
                corpus,
                self.training.TrainConfig(epochs=1, hidden=16, layers=1),
                Path(directory),
                log=logs.append,
            )
        self.assertIn("gap n/a", logs[0])
