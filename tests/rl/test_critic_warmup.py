"""Critic warm-up fits only the value head and stops on a fresh-probe plateau."""

import copy
import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestCriticWarmup(unittest.TestCase):
    def test_probe_scores_stored_values_against_gae_returns(self):
        from rl.critic_warmup import WarmupConfig, value_probe
        from rl.grpo_rollout import Episode
        from rl.ppo_rollout import Trajectory

        episode = Episode(
            1, 1, [object(), object(), object()], 4, 0, True, "game_over", 0
        )
        trajectory = Trajectory(
            episode, [1.0, 0.0, 3.0], [0.0, 0.0, 0.0], [1000, 1000, 1000], 99.0
        )
        probe = value_probe(
            [trajectory], WarmupConfig(reward_scale=1.0, gamma=1.0, gae_lambda=1.0)
        )
        self.assertEqual(probe["explained_variance"], 0.0)
        self.assertAlmostEqual(probe["value_loss"], 0.5 * (16 + 9 + 9) / 3, places=5)

    def test_equal_values_explain_the_probe(self):
        from rl.critic_warmup import WarmupConfig, value_probe
        from rl.grpo_rollout import Episode
        from rl.ppo_rollout import Trajectory

        episode = Episode(1, 1, [object(), object()], 3, 0, True, "game_over", 0)
        trajectory = Trajectory(episode, [1.0, 2.0], [3.0, 2.0], [1000, 1000], 99.0)
        probe = value_probe(
            [trajectory], WarmupConfig(reward_scale=1.0, gamma=1.0, gae_lambda=1.0)
        )
        self.assertEqual(probe["explained_variance"], 1.0)
        self.assertEqual(probe["value_loss"], 0.0)

    def test_plateau_requires_two_probes_that_do_not_improve(self):
        from rl.critic_warmup import plateau_reached

        rising = [
            {"explained_variance": 0.10, "value_loss": 0.40},
            {"explained_variance": 0.20, "value_loss": 0.30},
        ]
        flat = {"explained_variance": 0.205, "value_loss": 0.299}
        self.assertFalse(plateau_reached(rising))
        self.assertFalse(plateau_reached(rising + [flat]))
        self.assertTrue(plateau_reached(rising + [flat, flat]))
        bounced = rising + [flat, {"explained_variance": 0.30, "value_loss": 0.20}]
        self.assertFalse(plateau_reached(bounced))

    def test_zero_loss_does_not_count_as_a_further_improvement(self):
        from rl.critic_warmup import plateau_reached

        perfect = {"explained_variance": 1.0, "value_loss": 0.0}
        self.assertTrue(plateau_reached([perfect, perfect, perfect]))

    def test_fit_changes_only_the_value_head(self):
        import torch

        from rl.critic_warmup import WarmupConfig, fit_value, freeze_actor
        from rl.model import EditPolicy
        from rl.ppo_rollout import collect

        torch.manual_seed(0)
        policy = EditPolicy(hidden=16, layers=1)
        trajectories = [
            collect(policy, 3, s, "mm-current-6", max_ms=1000, max_decisions=8)
            for s in (3, 4)
        ]
        for i, trajectory in enumerate(trajectories):
            trajectory.rewards[-1] = float(2 + i)
        before = copy.deepcopy(policy.state_dict())
        freeze_actor(policy)
        result = fit_value(
            policy,
            trajectories,
            torch.optim.AdamW(policy.value.parameters(), lr=1e-2, weight_decay=0),
            WarmupConfig(epochs=2, batch_size=1),
        )
        self.assertGreater(result["optimizer_steps"], 0)
        self.assertLess(result["initial_value_error"], 1e-4)
        after = policy.state_dict()
        self.assertTrue(
            any(
                not torch.equal(before[key], after[key])
                for key in before
                if key.startswith("value.")
            )
        )
        self.assertTrue(
            all(
                torch.equal(before[key], after[key])
                for key in before
                if not key.startswith("value.")
            )
        )

    def test_rejected_seeds_name_the_allowed_groups(self):
        from rl.critic_warmup import validate_warmup_seeds

        with self.assertRaisesRegex(ValueError, "group 8"):
            validate_warmup_seeds([310, 318], [320], games_per_round=1)
        with self.assertRaisesRegex(ValueError, "group 9"):
            validate_warmup_seeds([310], [319], games_per_round=1)
        with self.assertRaisesRegex(ValueError, "300"):
            validate_warmup_seeds([300, 310], [320], games_per_round=1)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_warmup_seeds([310, 311], [311, 320], games_per_round=1)
