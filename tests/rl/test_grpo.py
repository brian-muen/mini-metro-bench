"""GRPO reward grouping, joint likelihoods, clipping and frozen-reference KL."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestGRPO(unittest.TestCase):
    def setUp(self):
        import torch

        from rl import grpo

        self.t, self.g = torch, grpo

    def test_group_advantages_compare_only_same_task_samples(self):
        t = self.t
        a = self.g.group_advantages([10, 20, 30, 40])
        self.assertAlmostEqual(float(a.mean()), 0, places=6)
        self.assertAlmostEqual(float(a.std(unbiased=False)), 1, places=6)
        self.assertTrue(t.allclose(a, self.g.group_advantages([110, 120, 130, 140])))
        self.assertTrue(t.equal(self.g.group_advantages([7, 7, 7, 7]), t.zeros(4)))
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.g.group_advantages([1])

    def test_joint_probability_includes_edit_and_its_conditional_duration(self):
        from env import MiniMetroEnv
        from harness.records.recorder import RecordingEnv
        from rl.graph import build_graph
        from rl.model import EditPolicy, collate

        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-6"))
        graph = build_graph(env.reset(seed=3)["structured"])
        policy = EditPolicy(hidden=16, layers=1)
        batch = collate([graph])
        edit, gap = self.g.distributions(
            policy, batch, self.t.ones(len(graph.candidates), dtype=self.t.bool)
        )
        logp = self.g.selected_log_prob(
            edit, gap, batch, self.t.tensor([1]), self.t.tensor([3])
        )
        self.assertTrue(self.t.allclose(logp, (edit[1] + gap[1, 3]).reshape(1)))
        self.assertAlmostEqual(float(edit.exp().sum()), 1, places=5)
        self.assertTrue(
            self.t.allclose(
                gap.exp().sum(-1), self.t.ones(len(graph.candidates)), atol=1e-5
            )
        )
        self.assertAlmostEqual(
            float(self.g.joint_kl(edit, gap, edit.detach(), gap.detach(), batch)[0]),
            0,
            places=6,
        )

    def test_masked_joint_kl_matches_brute_force_and_has_finite_gradients(self):
        from types import SimpleNamespace

        t = self.t
        logits = t.tensor([0.2, -0.3, 1.2], requires_grad=True)
        gap_logits = t.tensor(
            [[0.1, 0.5], [-0.4, 0.3], [0.2, -0.1]], requires_grad=True
        )
        mask = t.tensor([True, False, True])
        edit = logits.masked_fill(~mask, -t.inf).log_softmax(0)
        gap = gap_logits.log_softmax(-1)
        ref_edit = t.tensor([-0.4, 0.8, 0.1]).masked_fill(~mask, -t.inf).log_softmax(0)
        ref_gap = t.tensor([[0.5, -0.2], [0.0, 0.0], [-0.3, 0.7]]).log_softmax(-1)
        batch = SimpleNamespace(graphs=1, candidate_graph=t.zeros(3, dtype=t.long))
        kl = self.g.joint_kl(edit, gap, ref_edit, ref_gap, batch)[0]
        joint = edit[mask, None] + gap[mask]
        ref_joint = ref_edit[mask, None] + ref_gap[mask]
        expected = (joint.exp() * (joint - ref_joint)).sum()
        self.assertGreater(float(kl.detach()), 0)
        self.assertTrue(t.allclose(kl, expected, atol=1e-6))
        kl.backward()
        self.assertTrue(t.isfinite(logits.grad).all())
        self.assertTrue(t.isfinite(gap_logits.grad).all())
        self.assertEqual(float(logits.grad[1]), 0)
        self.assertTrue(t.equal(gap_logits.grad[1], t.zeros(2)))

    def test_clipping_handles_positive_and_negative_advantages(self):
        t = self.t
        new = t.tensor([1.5, 0.5]).log()
        loss, clipped = self.g.clipped_surrogate(
            new, t.zeros(2), t.tensor([1.0, -1.0]), 0.2
        )
        self.assertTrue(t.allclose(loss, t.tensor([-1.2, 0.8])))
        self.assertTrue(clipped.all())

    def test_rewarded_choice_probability_increases_without_a_value_model(self):
        t = self.t
        logits = t.zeros(2, requires_grad=True)
        old = logits.detach().log_softmax(0)
        advantages = self.g.group_advantages([10, 0])
        optimiser = t.optim.SGD([logits], lr=0.1)
        loss, _ = self.g.clipped_surrogate(logits.log_softmax(0), old, advantages, 0.2)
        loss.mean().backward()
        optimiser.step()
        self.assertGreater(float(logits.softmax(0)[0]), 0.5)

    def test_trajectory_weights_do_not_favor_more_decisions(self):
        weights = self.g.trajectory_weights([2, 8])
        self.assertAlmostEqual(float(weights[:2].sum()), 0.5)
        self.assertAlmostEqual(float(weights[2:].sum()), 0.5)
