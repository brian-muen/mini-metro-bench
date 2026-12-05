"""New runs step linear weights with Muon and decay the learning rate on a cosine."""

import importlib.util
import math
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class MuonAdamTest(unittest.TestCase):
    def test_linear_weights_use_muon_and_embeddings_stay_on_adam(self):
        from torch import nn

        from rl.model import EditPolicy
        from rl.muon_adam import MuonAdam

        policy = EditPolicy(hidden=8, layers=1)
        optimizer = MuonAdam(policy, 1e-4)
        muon_ids = {
            id(p) for group in optimizer.muon.param_groups for p in group["params"]
        }
        adam_ids = {
            id(p) for group in optimizer.adamw.param_groups for p in group["params"]
        }
        linear_ids = set()
        adam_expected = set()
        for module in policy.modules():
            if isinstance(module, nn.Linear):
                linear_ids.add(id(module.weight))
                adam_expected.add(id(module.bias))
            elif isinstance(module, nn.Embedding):
                adam_expected.add(id(module.weight))
            elif isinstance(module, nn.LayerNorm):
                adam_expected.add(id(module.weight))
                adam_expected.add(id(module.bias))
        self.assertEqual(muon_ids, linear_ids)
        self.assertEqual(adam_ids, adam_expected)
        self.assertEqual(
            optimizer.muon.param_groups[0]["adjust_lr_fn"], "match_rms_adamw"
        )
        self.assertEqual(optimizer.muon.param_groups[0]["weight_decay"], 0)
        self.assertEqual(optimizer.adamw.param_groups[0]["weight_decay"], 0)
        self.assertEqual(optimizer.muon.param_groups[0]["lr"], 1e-4)

    def test_one_step_moves_a_matrix_and_an_embedding(self):
        import torch

        from rl.model import EditPolicy
        from rl.muon_adam import MuonAdam

        torch.manual_seed(0)
        policy = EditPolicy(hidden=8, layers=1)
        optimizer = MuonAdam(policy, 1e-4)
        before_matrix = policy.embed_station.weight.detach().clone()
        before_embedding = policy.kind.weight.detach().clone()
        for parameter in policy.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        self.assertFalse(torch.equal(policy.embed_station.weight, before_matrix))
        self.assertFalse(torch.equal(policy.kind.weight, before_embedding))
        self.assertIn(
            "momentum_buffer", optimizer.muon.state[policy.embed_station.weight]
        )
        self.assertIn("exp_avg", optimizer.adamw.state[policy.kind.weight])

    def test_cosine_starts_at_the_base_rate_and_reaches_the_bottom_on_the_last_update(
        self,
    ):
        from rl.muon_adam import cosine_learning_rate

        self.assertEqual(cosine_learning_rate(1e-4, 1, 10000), 1e-4)
        self.assertAlmostEqual(cosine_learning_rate(1e-4, 5001, 10000), 0.5e-4)
        last = (10000 - 1) / 10000
        self.assertAlmostEqual(
            cosine_learning_rate(1e-4, 10000, 10000),
            1e-4 * 0.5 * (1.0 + math.cos(math.pi * last)),
        )
        self.assertGreater(cosine_learning_rate(1e-4, 10000, 10000), 0)
        with self.assertRaises(ValueError) as caught:
            cosine_learning_rate(1e-4, 3, 2)
        self.assertIn("3", str(caught.exception))
        self.assertIn("2", str(caught.exception))

    def test_adam_resume_keeps_its_rate_and_muon_resume_restores_momentum(self):
        import torch

        from rl.model import EditPolicy
        from rl.muon_adam import (
            FORMAT,
            build_optimizer,
            set_update_learning_rate,
        )

        policy = EditPolicy(hidden=8, layers=1)
        adam = torch.optim.AdamW(policy.parameters(), lr=2e-4, weight_decay=0)
        for parameter in policy.parameters():
            parameter.grad = torch.ones_like(parameter)
        adam.step()
        restored_adam = build_optimizer(policy, 1e-4, adam.state_dict())
        self.assertIsInstance(restored_adam, torch.optim.AdamW)
        rate = set_update_learning_rate(restored_adam, 1e-4, 2, 2)
        self.assertEqual(rate, 2e-4)
        self.assertEqual(restored_adam.param_groups[0]["lr"], 2e-4)

        fresh = EditPolicy(hidden=8, layers=1)
        muon = build_optimizer(fresh, 1e-4)
        for parameter in fresh.parameters():
            parameter.grad = torch.ones_like(parameter)
        muon.step()
        saved = muon.state_dict()
        self.assertEqual(saved["format"], FORMAT)
        restored = build_optimizer(fresh, 1e-4, saved)
        left = muon.muon.state[fresh.embed_station.weight]["momentum_buffer"]
        right = restored.muon.state[fresh.embed_station.weight]["momentum_buffer"]
        self.assertTrue(torch.equal(left, right))
        applied = set_update_learning_rate(restored, 1e-4, 2, 4)
        expected = 1e-4 * 0.5 * (1.0 + math.cos(math.pi * 0.25))
        self.assertAlmostEqual(applied, expected)
        self.assertAlmostEqual(restored.muon.param_groups[0]["lr"], expected)
        self.assertAlmostEqual(restored.adamw.param_groups[0]["lr"], expected)

        with self.assertRaises(ValueError) as caught:
            build_optimizer(fresh, 1e-4, {"format": "sgd"})
        self.assertIn("sgd", str(caught.exception))
