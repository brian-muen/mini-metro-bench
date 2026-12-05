"""PPO temporal credit, bootstrap boundaries, and actor/critic updates."""

import copy
import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStructuredPPO(unittest.TestCase):
    def test_gae_assigns_late_reward_and_ignores_terminal_bootstrap(self):
        from rl.ppo import gae

        advantage, returns = gae(
            [0.0, 2.0], [0.5, 1.0], 999.0, True, [1000, 1000], gamma=1.0, lam=1.0
        )
        self.assertEqual(returns.tolist(), [2.0, 2.0])
        self.assertEqual(advantage.tolist(), [1.5, 1.0])

    def test_truncation_bootstraps_with_elapsed_time_discount(self):
        from rl.ppo import gae

        advantage, returns = gae(
            [1.0], [0.0], 8.0, False, [2000], gamma=0.5, lam=0.95, unit_ms=1000
        )
        self.assertEqual(returns.tolist(), [3.0])
        self.assertEqual(advantage.tolist(), [3.0])

    def test_zero_time_edit_does_not_discount_future_value(self):
        from rl.ppo import gae

        _, returns = gae([0.0], [0.0], 8.0, False, [0], gamma=0.5, lam=0.95)
        self.assertEqual(returns.tolist(), [8.0])

    def test_rollout_uses_same_proposals_and_accounts_for_delivery_deltas(self):
        import torch

        from rl.grpo_rollout import rollout
        from rl.model import EditPolicy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1)
        a = rollout(policy, 3, 7, "mm-current-6", max_ms=1000, max_decisions=8)
        b = collect(policy, 3, 7, "mm-current-6", max_ms=1000, max_decisions=8)
        self.assertEqual(a.summary(), b.episode.summary())
        self.assertEqual(
            [(s.action, s.duration) for s in a.steps],
            [(s.action, s.duration) for s in b.episode.steps],
        )
        self.assertEqual(sum(b.rewards), b.episode.deliveries)
        self.assertEqual(sum(b.elapsed_ms), b.episode.time_ms)
        self.assertEqual(len(b.values), len(b.episode.steps))
        self.assertTrue(
            torch.isfinite(torch.tensor(b.values + [b.bootstrap_value])).all()
        )
        self.assertEqual(b.episode.termination, "time_cap")

    def test_update_trains_value_and_actor_without_mutating_collected_data(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, update_policy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1)
        trajectories = [
            collect(policy, 3, s, "mm-current-6", max_ms=1000, max_decisions=8)
            for s in [3, 4]
        ]
        for i, t in enumerate(trajectories):
            t.rewards[-1] = float(2 + i)
        before = copy.deepcopy(policy.state_dict())
        old = [s.old_log_prob for t in trajectories for s in t.episode.steps]
        result = update_policy(
            policy,
            None,
            trajectories,
            torch.optim.Adam(policy.parameters(), lr=1e-3),
            PPOConfig(epochs=2, batch_size=1, target_kl=0),
        )
        self.assertGreater(result["optimizer_steps"], 0)
        self.assertTrue(
            any(
                not torch.equal(v, policy.state_dict()[k])
                for k, v in before.items()
                if k.startswith("value.")
            )
        )
        self.assertTrue(
            any(
                not torch.equal(v, policy.state_dict()[k])
                for k, v in before.items()
                if k.startswith("gap.")
            )
        )
        self.assertEqual(
            old, [s.old_log_prob for t in trajectories for s in t.episode.steps]
        )

    def test_a_stale_stored_probability_still_takes_an_adam_step(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, update_policy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1)
        t = collect(policy, 3, 7, "mm-current-6", max_ms=1000, max_decisions=8)
        t.episode.steps[0].old_log_prob += 0.1
        before = copy.deepcopy(policy.state_dict())
        result = update_policy(
            policy,
            None,
            [t],
            torch.optim.Adam(policy.parameters(), lr=1e-3),
            PPOConfig(target_kl=0),
        )
        self.assertGreater(result["optimizer_steps"], 0)
        self.assertTrue(
            any(not torch.equal(v, policy.state_dict()[k]) for k, v in before.items())
        )

    def test_large_old_policy_drift_stops_remaining_minibatches(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, update_policy
        from rl.ppo_rollout import collect

        torch.manual_seed(42)
        policy = EditPolicy(hidden=16, layers=1)
        ts = [
            collect(policy, 3, s, "mm-current-6", max_ms=1000, max_decisions=8)
            for s in [3, 4]
        ]
        for i, t in enumerate(ts):
            t.rewards[-1] = float(i + 1)
        result = update_policy(
            policy,
            None,
            ts,
            torch.optim.Adam(policy.parameters(), lr=0.1),
            PPOConfig(epochs=4, batch_size=1, target_kl=1e-6),
        )
        self.assertTrue(result["early_stopped"])
        self.assertGreater(result["optimizer_steps"], 0)
        self.assertLess(
            result["optimizer_steps"], 4 * sum(len(t.episode.steps) for t in ts)
        )

    def test_incomplete_transition_ledger_fails_before_update(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, update_policy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1)
        t = collect(policy, 3, 7, "mm-current-6", max_ms=1000, max_decisions=8)
        t.rewards.append(0.0)
        with self.assertRaisesRegex(ValueError, "transition ledger"):
            update_policy(
                policy, None, [t], torch.optim.Adam(policy.parameters()), PPOConfig()
            )

    def test_invalid_gae_inputs_and_configs_are_actionable(self):
        from rl.ppo import PPOConfig, gae

        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            gae([1.0], [], 0.0, True, [1])
        for settings in [
            {"gamma": 0},
            {"gae_lambda": 1.1},
            {"reward_scale": 0},
            {"games_per_update": 0},
            {"target_kl": -1},
            {"reference_kl_coef": -0.1},
            {"reference_kl_decay": 0},
            {"reference_kl_decay": 1.1},
            {"stale_overlap": "yes"},
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                PPOConfig(**settings).validate()

    def test_pretrained_kl_is_teacher_given_student_and_pulls_the_actor(self):
        import torch

        from rl.grpo import distributions, joint_kl
        from rl.model import EditPolicy, collate
        from rl.ppo import PPOConfig, pretrained_kl, update_policy
        from rl.ppo_rollout import collect

        torch.manual_seed(0)
        policy = EditPolicy(hidden=16, layers=1)
        with torch.no_grad():
            for parameter in policy.value.parameters():
                parameter.zero_()
        trajectories = [
            collect(policy, 3, seed, "mm-current-6", max_ms=1000, max_decisions=8)
            for seed in (3, 4)
        ]
        for trajectory in trajectories:
            trajectory.rewards[:] = [0.0 for _ in trajectory.rewards]
        steps = [
            step for trajectory in trajectories for step in trajectory.episode.steps
        ]
        reference = copy.deepcopy(policy).eval()
        reference.requires_grad_(False)
        batch = collate([step.graph for step in steps])
        support = torch.cat([step.support for step in steps])
        edit, gap = distributions(policy, batch, support)
        ref_edit, ref_gap = distributions(reference, batch, support)
        self.assertLess(
            float(pretrained_kl(edit, gap, ref_edit, ref_gap, batch).detach().max()),
            1e-5,
        )
        with torch.no_grad():
            reference.score_main[2].weight.add_(1)
        ref_edit, ref_gap = distributions(reference, batch, support)
        teacher = pretrained_kl(edit, gap, ref_edit, ref_gap, batch)
        student = joint_kl(edit, gap, ref_edit, ref_gap, batch)
        self.assertFalse(torch.allclose(teacher, student, atol=1e-4))
        self.assertTrue(
            torch.allclose(teacher, joint_kl(ref_edit, ref_gap, edit, gap, batch))
        )
        before_reference = copy.deepcopy(reference.state_dict())
        before_policy = copy.deepcopy(policy.state_dict())
        before_kl = float(teacher.mean())
        result = update_policy(
            policy,
            reference,
            trajectories,
            torch.optim.Adam(policy.parameters(), lr=0.05),
            PPOConfig(
                epochs=1,
                batch_size=64,
                target_kl=0,
                value_coef=0,
                entropy_coef=0,
                reference_kl_coef=0.2,
                reference_kl_decay=0.9995,
                max_grad_norm=10,
            ),
            update=1,
        )
        edit, gap = distributions(policy, batch, support)
        after_kl = float(pretrained_kl(edit, gap, ref_edit, ref_gap, batch).mean())
        self.assertEqual(result["reference_kl_coef"], 0.2)
        self.assertAlmostEqual(result["loss"], 0.2 * result["reference_kl"], places=4)
        self.assertGreater(before_kl, 1e-3)
        self.assertLess(after_kl, before_kl)
        self.assertTrue(
            all(
                torch.equal(value, reference.state_dict()[key])
                for key, value in before_reference.items()
            )
        )
        self.assertFalse(
            torch.equal(
                before_policy["score_main.2.weight"],
                policy.state_dict()["score_main.2.weight"],
            )
        )

    def test_reference_kl_still_trains_the_value_head(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, update_policy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1)
        trajectories = [
            collect(policy, 3, seed, "mm-current-6", max_ms=1000, max_decisions=8)
            for seed in (3, 4)
        ]
        for index, trajectory in enumerate(trajectories):
            trajectory.rewards[-1] = float(2 + index)
        reference = copy.deepcopy(policy).eval()
        reference.requires_grad_(False)
        before = copy.deepcopy(policy.state_dict())
        frozen = copy.deepcopy(reference.state_dict())
        update_policy(
            policy,
            reference,
            trajectories,
            torch.optim.Adam(policy.parameters(), lr=1e-3),
            PPOConfig(
                epochs=2,
                batch_size=1,
                target_kl=0,
                reference_kl_coef=0.2,
                reference_kl_decay=0.9995,
            ),
            update=2,
        )
        self.assertTrue(
            any(
                not torch.equal(value, policy.state_dict()[key])
                for key, value in before.items()
                if key.startswith("value.")
            )
        )
        self.assertTrue(
            any(
                not torch.equal(value, policy.state_dict()[key])
                for key, value in before.items()
                if key.startswith("gap.")
            )
        )
        self.assertTrue(
            all(
                torch.equal(value, reference.state_dict()[key])
                for key, value in frozen.items()
            )
        )

    def test_reference_kl_coefficient_decays_after_the_first_update(self):
        from rl.ppo import PPOConfig, reference_kl_coefficient

        config = PPOConfig(reference_kl_coef=0.2, reference_kl_decay=0.9995)
        self.assertEqual(reference_kl_coefficient(config, 1), 0.2)
        self.assertAlmostEqual(reference_kl_coefficient(config, 2), 0.2 * 0.9995)
        self.assertAlmostEqual(reference_kl_coefficient(config, 16), 0.2 * 0.9995**15)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            reference_kl_coefficient(config, 0)

    def test_untethered_ppo_rejects_a_reference_and_a_tether_requires_one(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, update_policy
        from rl.ppo_rollout import collect

        policy = EditPolicy(hidden=16, layers=1)
        trajectory = collect(policy, 3, 7, "mm-current-6", max_ms=1000, max_decisions=8)
        reference = copy.deepcopy(policy)
        with self.assertRaisesRegex(ValueError, "pass reference=None"):
            update_policy(
                policy,
                reference,
                [trajectory],
                torch.optim.Adam(policy.parameters()),
                PPOConfig(),
            )
        with self.assertRaisesRegex(ValueError, "frozen pretrained"):
            update_policy(
                policy,
                None,
                [trajectory],
                torch.optim.Adam(policy.parameters()),
                PPOConfig(reference_kl_coef=0.2),
            )
