"""GRPO actor updates and compatibility with existing BC deployment checkpoints."""

import copy
import importlib.util
import itertools
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestGRPOTraining(unittest.TestCase):
    def setUp(self):
        import torch

        from env import MiniMetroEnv
        from rl import grpo_training
        from rl.graph import build_graph
        from rl.grpo import distributions
        from rl.grpo_rollout import Decision, Episode
        from rl.model import EditPolicy, collate

        self.t, self.mod = torch, grpo_training
        self.policy = EditPolicy(hidden=16, layers=1)
        self.reference = copy.deepcopy(self.policy).requires_grad_(False)
        graph = build_graph(
            MiniMetroEnv(rules_preset="mm-current-6").reset(seed=3)["structured"]
        )
        support = torch.ones(len(graph.candidates), dtype=torch.bool)
        with torch.no_grad():
            edit, gap = distributions(self.policy, collate([graph]), support)
        self.episodes = [
            Episode(
                3,
                i,
                [Decision(graph, support, 0, i, float(edit[0] + gap[0, i]))],
                reward,
                1000,
                True,
                "game_over",
                0,
            )
            for i, reward in enumerate([20, 0])
        ]

    def test_update_changes_actor_but_not_reference_or_value_head(self):
        before = {k: v.clone() for k, v in self.policy.state_dict().items()}
        ref_before = {k: v.clone() for k, v in self.reference.state_dict().items()}
        result = self.mod.update_policy(
            self.policy,
            self.reference,
            self.episodes,
            self.t.optim.Adam(self.policy.parameters(), lr=0.001),
            self.mod.GRPOConfig(epochs=1),
        )
        self.assertGreater(result["reward_std"], 0)
        self.assertLess(result["initial_ratio_error"], 1e-5)
        self.assertTrue(
            all(
                self.t.equal(v, ref_before[k])
                for k, v in self.reference.state_dict().items()
            )
        )
        self.assertTrue(
            all(
                self.t.equal(v, before[k])
                for k, v in self.policy.state_dict().items()
                if k.startswith("value.")
            )
        )
        self.assertTrue(
            any(
                not self.t.equal(v, before[k])
                for k, v in self.policy.state_dict().items()
                if k.startswith("gap.")
            )
        )

    def test_stale_rollout_likelihood_is_rejected_before_update(self):
        self.episodes[0].steps[0].old_log_prob += 0.1
        before = {k: v.clone() for k, v in self.policy.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, "stored rollout likelihood"):
            self.mod.update_policy(
                self.policy,
                self.reference,
                self.episodes,
                self.t.optim.Adam(self.policy.parameters()),
                self.mod.GRPOConfig(),
            )
        self.assertTrue(
            all(self.t.equal(v, before[k]) for k, v in self.policy.state_dict().items())
        )

    def test_worker_transport_round_trip(self):
        import multiprocessing
        import pickle
        from concurrent.futures import ProcessPoolExecutor

        from rl.grpo_rollout import rollout_job
        from rl.training import CHECKPOINT_FORMAT, TrainConfig

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            base = {
                "format": CHECKPOINT_FORMAT,
                "config": json.dumps(asdict(TrainConfig(hidden=16, layers=1))),
                "rules_preset": "mm-current-6",
                "corpus_digest": "test",
                "metrics": "{}",
            }
            self.mod.write_checkpoint(
                path, self.policy, base, self.mod.GRPOConfig(), {}
            )
            job = (str(path), 3, 0, 1000, 8, str(Path(directory) / "record.json"))
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                payload = pool.submit(rollout_job, job).result(timeout=60)
            self.assertIsInstance(payload, bytes)
            episode = pickle.loads(payload)
            self.assertEqual(episode.seed, 3)
            self.assertTrue(episode.steps)
            self.assertTrue(self.t.isfinite(episode.steps[0].support.float()).all())

    def test_mixing_map_seeds_is_not_a_group(self):
        self.episodes[1].seed = 4
        with self.assertRaisesRegex(ValueError, "same map seed"):
            self.mod.update_policy(
                self.policy,
                self.reference,
                self.episodes,
                self.t.optim.Adam(self.policy.parameters()),
                self.mod.GRPOConfig(),
            )

    def test_checkpoint_stays_loadable_by_existing_policy_player(self):
        from rl.training import CHECKPOINT_FORMAT, TrainConfig, load_policy

        base = {
            "format": CHECKPOINT_FORMAT,
            "config": json.dumps(asdict(TrainConfig(hidden=16, layers=1))),
            "rules_preset": "mm-current-6",
            "corpus_digest": "test",
            "metrics": "{}",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            self.mod.write_checkpoint(
                path, self.policy, base, self.mod.GRPOConfig(), {"update": 1}
            )
            loaded, meta = load_policy(path)
        self.assertEqual(meta["rules_preset"], "mm-current-6")
        self.assertTrue(
            all(
                self.t.equal(v, loaded.state_dict()[k])
                for k, v in self.policy.state_dict().items()
            )
        )

    def _group(self, sizes):
        from rl.grpo import distributions
        from rl.grpo_rollout import Decision, Episode
        from rl.model import collate

        graph = self.episodes[0].steps[0].graph
        support = self.episodes[0].steps[0].support
        with self.t.no_grad():
            edit, gap = distributions(self.policy, collate([graph]), support)
        episodes = []
        for member, size in enumerate(sizes):
            steps = [
                Decision(
                    graph,
                    support,
                    0,
                    (member + k) % gap.shape[1],
                    float(edit[0] + gap[0, (member + k) % gap.shape[1]]),
                )
                for k in range(size)
            ]
            episodes.append(
                Episode(3, member, steps, 10 * member, 1000, True, "game_over", 0)
            )
        return episodes

    def _run(self, episodes, config, drop):
        """One update; ``drop`` is None (unprepared) or the batches to discard."""

        policy = copy.deepcopy(self.policy)
        reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
        optimiser = self.t.optim.Adam(policy.parameters(), lr=0.01)
        prepared = None
        if drop is not None:
            prepared = self.mod.PreparedGroup(reference, config, len(episodes))
            for episode in episodes:
                prepared.add(episode)
            for start in drop:
                prepared.batches.pop(start, None)
        metrics = self.mod.update_policy(
            policy, reference, episodes, optimiser, config, prepared=prepared
        )
        return metrics, policy.state_dict(), optimiser.state_dict()["state"], prepared

    def test_prepared_batches_give_the_same_update_bit_for_bit(self):
        episodes = self._group([3, 5, 2, 4])
        config = self.mod.GRPOConfig(epochs=2, batch_size=4)
        plain_metrics, plain_weights, plain_moments, _ = self._run(
            episodes, config, None
        )
        for drop in ((), (4,), (0, 12), (0, 4, 8, 12)):
            with self.subTest(unprepared=drop):
                metrics, weights, moments, _ = self._run(episodes, config, drop)
                self.assertEqual(metrics, plain_metrics)
                for key, value in plain_weights.items():
                    self.assertTrue(self.t.equal(weights[key], value), key)
                for index, state in plain_moments.items():
                    for name, value in state.items():
                        self.assertTrue(self.t.equal(moments[index][name], value))

    def test_a_batch_is_prepared_once_every_game_up_to_it_has_arrived(self):
        episodes = self._group([3, 5, 2, 4])
        config = self.mod.GRPOConfig(batch_size=4)
        reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
        prepared = self.mod.PreparedGroup(reference, config, 4)
        # 3, 8, 10 and 14 steps: batch 8 waits for the last game, batch 12 is short.
        expected = [[], [0, 4], [0, 4], [0, 4, 8, 12]]
        for episode, batches in zip(episodes, expected):
            prepared.add(episode)
            self.assertEqual(sorted(prepared.batches), batches)
        with self.assertRaisesRegex(ValueError, "already has its 4 games"):
            prepared.add(episodes[0])

    def test_nothing_is_prepared_for_a_reference_that_is_not_frozen(self):
        episodes = self._group([4, 4])
        reference = copy.deepcopy(self.policy)
        prepared = self.mod.PreparedGroup(
            reference, self.mod.GRPOConfig(batch_size=4), 2
        )
        for episode in episodes:
            prepared.add(episode)
        self.assertEqual(prepared.batches, {})
        self.assertTrue(reference.training)
        self.assertTrue(all(p.requires_grad for p in reference.parameters()))

    def test_a_prepared_group_must_be_this_updates_group(self):
        episodes = self._group([2, 2])
        config = self.mod.GRPOConfig(batch_size=2)
        reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
        prepared = self.mod.PreparedGroup(reference, config, 2)
        for episode in episodes:
            prepared.add(episode)
        for others in (
            (self._group([2, 2]), reference, config),
            (episodes, copy.deepcopy(reference), config),
            (episodes, reference, self.mod.GRPOConfig(batch_size=3)),
        ):
            with self.subTest(), self.assertRaisesRegex(ValueError, "another group"):
                self.mod.update_policy(
                    copy.deepcopy(self.policy),
                    others[1],
                    others[0],
                    self.t.optim.Adam(self.policy.parameters()),
                    others[2],
                    prepared=prepared,
                )

    def test_a_batch_that_fails_to_prepare_fails_in_the_update_as_before(self):
        episodes = self._group([2, 2])
        episodes[1].steps[0].support = self.t.zeros_like(episodes[1].steps[0].support)
        config = self.mod.GRPOConfig(batch_size=2)
        errors = []
        for drop in (None, ()):
            with self.assertRaises(ValueError) as caught:
                self._run(episodes, config, drop)
            errors.append(str(caught.exception))
        self.assertEqual(errors[0], errors[1])
        self.assertIn("no supported proposal", errors[0])

    def test_a_reference_with_hooks_or_its_own_forward_is_run_every_time(self):
        episodes = self._group([2, 2])
        config = self.mod.GRPOConfig(epochs=2, batch_size=4)
        for fail_on, attach in itertools.product((1, 2), ("hook", "forward")):
            with self.subTest(failing_call=fail_on, attached=attach):
                reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
                calls = []

                def count(fail_on=fail_on, calls=calls):
                    calls.append(1)
                    if len(calls) == fail_on:
                        raise ValueError(f"reference call {fail_on}")

                if attach == "hook":
                    reference.register_forward_pre_hook(lambda module, args: count())
                else:
                    shipped = reference.forward

                    def forward(*args, shipped=shipped, **kwargs):
                        count()
                        return shipped(*args, **kwargs)

                    reference.forward = forward
                prepared = self.mod.PreparedGroup(reference, config, 2)
                for episode in episodes:
                    prepared.add(episode)
                self.assertEqual(prepared.batches, {})
                with self.assertRaisesRegex(ValueError, f"reference call {fail_on}"):
                    self.mod.update_policy(
                        copy.deepcopy(self.policy),
                        reference,
                        episodes,
                        self.t.optim.Adam(self.policy.parameters()),
                        config,
                        prepared=prepared,
                    )

    def test_an_unprepared_update_collates_every_epoch_afresh(self):
        episodes = self._group([3, 5])
        config = self.mod.GRPOConfig(epochs=2, batch_size=4)
        shipped, calls = self.mod.collate, []

        def collate(graphs):
            calls.append(len(graphs))
            return shipped(graphs)

        with mock.patch.object(self.mod, "collate", collate):
            self._run(episodes, config, None)
        self.assertEqual(calls, [4, 4] * 2)

    def test_a_policy_that_changes_its_batch_gets_fresh_batches(self):
        episodes = self._group([3, 5])
        config = self.mod.GRPOConfig(epochs=2, batch_size=4)
        results = []

        def nudge(module, args):
            args[0].global_features.add_(1e-4)

        for drop in (None, ()):
            policy = copy.deepcopy(self.policy)
            policy.register_forward_pre_hook(nudge)
            reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
            prepared = None
            if drop is not None:
                prepared = self.mod.PreparedGroup(reference, config, len(episodes))
                for episode in episodes:
                    prepared.add(episode)
            optimiser = self.t.optim.Adam(policy.parameters(), lr=0.01)
            results.append(
                self.mod.update_policy(
                    policy, reference, episodes, optimiser, config, prepared=prepared
                )
            )
        self.assertEqual(results[1], results[0])

    def test_batches_prepared_before_the_reference_changed_are_redone(self):
        def in_place(reference):
            with self.t.no_grad():
                next(reference.parameters()).add_(1.0)

        def through_data(reference):
            next(reference.parameters()).data.view(-1)[0].add_(1.0)

        def swapped_data(reference):
            parameter = next(reference.parameters())
            parameter.data = parameter.data + 1.0

        for edit in (in_place, through_data, swapped_data):
            with self.subTest(edit=edit.__name__):
                self._check_reference_edit(edit)

    def _check_reference_edit(self, edit):
        episodes = self._group([4, 4])
        config = self.mod.GRPOConfig(epochs=2, batch_size=4)
        results = []
        for prepare in (False, True):
            policy = copy.deepcopy(self.policy)
            reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
            prepared = None
            if prepare:
                prepared = self.mod.PreparedGroup(reference, config, 2)
                prepared.add(episodes[0])
                self.assertEqual(sorted(prepared.batches), [0])
            edit(reference)
            if prepare:
                prepared.add(episodes[1])
                self.assertEqual(sorted(prepared.batches), [0, 4])
            results.append(
                self.mod.update_policy(
                    policy,
                    reference,
                    episodes,
                    self.t.optim.Adam(policy.parameters(), lr=0.01),
                    config,
                    prepared=prepared,
                )
            )
        self.assertEqual(results[1], results[0])
        # Changed after the last game arrived: nothing prepared is used.
        policy = copy.deepcopy(self.policy)
        reference = copy.deepcopy(self.policy).eval().requires_grad_(False)
        prepared = self.mod.PreparedGroup(reference, config, 2)
        for episode in episodes:
            prepared.add(episode)
        edit(reference)
        metrics = self.mod.update_policy(
            policy,
            reference,
            episodes,
            self.t.optim.Adam(policy.parameters(), lr=0.01),
            config,
            prepared=prepared,
        )
        self.assertEqual(metrics, results[0])

    def test_invalid_config_does_not_start_rollouts(self):
        for settings in (
            {"group_size": 1},
            {"learning_rate": float("nan")},
            {"clip": 0},
            {"beta": -1},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.mod.GRPOConfig(**settings).validate()
