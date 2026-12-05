"""Sampled control proposals retain exact likelihoods and reproducible games."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestGRPORollout(unittest.TestCase):
    def test_reproducible_sampler_and_replay_without_global_rng_changes(self):
        import torch

        from harness.records.record import load_record
        from harness.records.replay import verify_record
        from rl.grpo import distributions, selected_log_prob
        from rl.grpo_rollout import rollout
        from rl.model import EditPolicy, collate

        policy = EditPolicy(hidden=16, layers=1).eval()
        before = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            first = rollout(
                policy,
                3,
                12,
                "mm-current-6",
                max_ms=1000,
                max_decisions=32,
                record_path=path,
            )
            second = rollout(
                policy, 3, 12, "mm-current-6", max_ms=1000, max_decisions=32
            )
            self.assertTrue(verify_record(load_record(path)).ok)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(
            [(s.action, s.duration) for s in first.steps],
            [(s.action, s.duration) for s in second.steps],
        )
        self.assertEqual(first.summary(), second.summary())
        self.assertLessEqual(first.time_ms, 1000)
        self.assertEqual(first.termination, "time_cap")
        for step in first.steps:
            batch = collate([step.graph])
            edits, gaps = distributions(policy, batch, step.support)
            logp = selected_log_prob(
                edits,
                gaps,
                batch,
                torch.tensor([step.action]),
                torch.tensor([step.duration]),
            )
            self.assertAlmostEqual(float(logp), step.old_log_prob, places=5)

    def test_proposals_skip_zero_time_ticks_like_greedy_deployment(self):
        from unittest.mock import patch

        from env import MiniMetroEnv
        from rl.grpo_rollout import rollout
        from rl.model import EditPolicy

        original, proposal_durations = MiniMetroEnv.step, []

        def observe_step(env, action=None, dt_ms=None):
            if action is not None and (dt_ms is None or dt_ms == 0):
                proposal_durations.append(dt_ms)
            return original(env, action, dt_ms)

        with patch.object(MiniMetroEnv, "step", observe_step):
            result = rollout(
                EditPolicy(hidden=16, layers=1),
                3,
                0,
                "mm-current-6",
                max_ms=1000,
                max_decisions=8,
            )
        self.assertTrue(result.steps)
        self.assertTrue(proposal_durations)
        self.assertTrue(all(value is None for value in proposal_durations))

    def test_weekly_support_has_only_shop_choices_and_preserves_candidates(self):
        from rl.edit_actions import Edit
        from rl.grpo_rollout import proposal_support

        candidates = [
            Edit("wait"),
            Edit("choose_offer", offer=0),
            Edit("create", station=0, other=1),
        ]
        self.assertEqual(
            proposal_support(candidates, pending=True).tolist(), [False, True, False]
        )
        self.assertEqual(
            proposal_support(candidates, pending=False).tolist(), [True, True, True]
        )

    def test_rejected_proposal_keeps_its_sampled_likelihood_in_the_trajectory(self):
        from unittest.mock import patch

        from env import MiniMetroEnv
        from rl.grpo_rollout import rollout
        from rl.model import EditPolicy

        original = MiniMetroEnv.step
        rejected = []

        def reject_once(env, action=None, dt_ms=None):
            if action and action.get("type") != "noop" and not rejected:
                rejected.append(action)
                return env.observe(), 0, False, {"action_ok": False}
            return original(env, action, dt_ms)

        with patch.object(MiniMetroEnv, "step", reject_once):
            result = rollout(
                EditPolicy(hidden=16, layers=1),
                3,
                1,
                "mm-current-6",
                max_ms=6000,
                max_decisions=32,
            )
        self.assertTrue(rejected)
        self.assertGreaterEqual(result.rejected, 1)
        self.assertTrue(result.steps)
        self.assertGreaterEqual(result.time_ms, 5000)

    def test_csim_rollout_accounts_for_every_delivery(self):
        from rl.grpo_rollout import rollout
        from rl.model import EditPolicy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1).eval()
        episode = rollout(
            policy,
            300,
            0,
            "mm-current-6",
            max_ms=20_000,
            max_decisions=6,
            simulator="csim",
        )
        self.assertEqual(episode.seed, 300)
        self.assertGreater(episode.time_ms, 0)
        self.assertLessEqual(len(episode.steps), 6)
        trajectory = collect(
            policy,
            300,
            0,
            "mm-current-6",
            max_ms=20_000,
            max_decisions=6,
            simulator="csim",
        )
        self.assertEqual(sum(trajectory.rewards), trajectory.episode.deliveries)
        self.assertEqual(len(trajectory.rewards), len(trajectory.episode.steps))
