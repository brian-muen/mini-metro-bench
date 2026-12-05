"""Learning tensors move together; CPU remains the default rollout device."""

import copy
import importlib.util
import unittest
from dataclasses import fields

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestLearningDevice(unittest.TestCase):
    def test_graph_batch_transfer_preserves_indices_and_values(self):
        import torch

        from rl.edit_dataset import convert_record
        from rl.graph import build_graph
        from rl.model import collate
        from tests.rl.test_edit_dataset import _record

        rows, _ = convert_record(_record())
        batch = collate([build_graph(row["state"]) for row in rows])
        moved = batch.to("cpu")
        self.assertIsNot(batch, moved)
        for field in fields(batch):
            left, right = getattr(batch, field.name), getattr(moved, field.name)
            if torch.is_tensor(left):
                self.assertTrue(torch.equal(left, right), field.name)
                self.assertEqual(right.device.type, "cpu")
            else:
                self.assertEqual(left, right)

    def test_unavailable_cuda_fails_before_creating_run(self):
        from unittest.mock import patch

        from rl.learning import resolve_device

        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "cuda.*available"):
                resolve_device("cuda")

    def test_whole_group_grpo_matches_accumulated_update(self):
        import torch

        from rl.grpo_rollout import rollout
        from rl.grpo_training import GRPOConfig, update_policy
        from rl.model import EditPolicy

        torch.manual_seed(37)
        policy = EditPolicy(hidden=16, layers=1)
        torch.set_num_threads(1)
        with torch.no_grad():
            episodes = [
                rollout(policy, 3, seed, "mm-current-6", max_ms=1000, max_decisions=4)
                for seed in (1, 2)
            ]
        episodes[0].deliveries = 2
        episodes[1].deliveries = 4
        actors = [copy.deepcopy(policy), copy.deepcopy(policy)]
        for actor, whole in zip(actors, (False, True)):
            reference = copy.deepcopy(policy).eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-4, weight_decay=0)
            update_policy(
                actor,
                reference,
                episodes,
                optimizer,
                GRPOConfig(epochs=1, batch_size=1, whole_group_batch=whole),
            )
        for key, value in actors[0].state_dict().items():
            # The same objective can sum in a different floating-point order.
            # Compare its gradients, rather than requiring bitwise Adam updates.
            first = dict(actors[0].named_parameters()).get(key)
            second = dict(actors[1].named_parameters()).get(key)
            if first is not None and first.grad is not None:
                torch.testing.assert_close(
                    first.grad, second.grad, atol=1e-6, rtol=1e-4
                )
