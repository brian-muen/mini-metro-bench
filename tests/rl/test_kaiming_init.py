"""A PPO run can start from Kaiming uniform weights instead of a checkpoint."""

import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class KaimingInitTest(unittest.TestCase):
    def test_linear_and_embedding_weights_match_kaiming_uniform(self):
        import torch
        from torch import nn

        from rl.kaiming_init import kaiming_uniform_policy
        from rl.model import EditPolicy

        torch.manual_seed(7)
        policy = kaiming_uniform_policy(hidden=8, layers=1)
        torch.manual_seed(7)
        expected = EditPolicy(hidden=8, layers=1)
        for module in expected.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                bound = module.weight.shape[1] ** -0.5
                nn.init.uniform_(module.bias, -bound, bound)
            elif isinstance(module, nn.Embedding):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
        expected_weights = dict(expected.named_parameters())
        for name, value in policy.named_parameters():
            self.assertTrue(torch.equal(value, expected_weights[name]), name)
        for module in policy.modules():
            if isinstance(module, nn.LayerNorm):
                self.assertTrue(
                    torch.equal(module.weight, torch.ones_like(module.weight))
                )
                self.assertTrue(torch.equal(module.bias, torch.zeros_like(module.bias)))
        self.assertGreater(policy.embed_station.weight.abs().sum().item(), 0)

    def test_checkpoint_is_loadable_and_repeats_for_the_same_seed(self):
        import torch

        from rl.kaiming_init import INIT_NAME, write_kaiming_checkpoint
        from rl.training import load_policy

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.pt"
            second = root / "b.pt"
            write_kaiming_checkpoint(first, rules_preset="mini-metro-env", seed=3)
            write_kaiming_checkpoint(second, rules_preset="mini-metro-env", seed=3)
            left, meta = load_policy(first)
            right, _ = load_policy(second)
            self.assertEqual(meta["rules_preset"], "mini-metro-env")
            self.assertEqual(meta["corpus_digest"], INIT_NAME)
            self.assertEqual(
                json.loads(torch.load(first, weights_only=True)["metrics"])[
                    "initialization"
                ],
                INIT_NAME,
            )
            for name, value in left.named_parameters():
                self.assertTrue(
                    torch.equal(value, dict(right.named_parameters())[name]), name
                )
            write_kaiming_checkpoint(
                root / "other.pt", rules_preset="mini-metro-env", seed=4
            )
            other, _ = load_policy(root / "other.pt")
            self.assertFalse(
                torch.equal(left.embed_station.weight, other.embed_station.weight)
            )

    def test_python_and_csim_presets(self):
        from rl.kaiming_init import scratch_rules_preset
        from rules_presets import CURRENT_RULES_PRESET

        self.assertEqual(scratch_rules_preset("csim"), "mini-metro-env")
        self.assertEqual(scratch_rules_preset("python"), CURRENT_RULES_PRESET)
        with self.assertRaises(ValueError) as caught:
            scratch_rules_preset("pixel")
        self.assertIn("pixel", str(caught.exception))
        self.assertIn("csim", str(caught.exception))


class _InlinePool:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, function, jobs):
        return map(function, jobs)

    def submit(self, function, *args, **kwargs):
        function(*args, **kwargs)
        raise AssertionError("a stopping rollout must not return a future")


@unittest.skipUnless(HAS_TORCH, "requires torch")
class FromScratchRunTest(unittest.TestCase):
    def test_csim_run_writes_a_kaiming_source_before_the_first_game(self):
        import torch

        from rl.kaiming_init import kaiming_uniform_policy
        from rl.on_policy_run import train_run
        from rl.ppo import PPOConfig, update_policy, write_checkpoint
        from rl.training import load_policy

        def evaluation(job):
            return {
                "seed": job[1],
                "deliveries": 1,
                "game_over": True,
                "stalled": False,
            }

        def stop(_job):
            raise RuntimeError("stop before games")

        config = PPOConfig(
            updates=1,
            games_per_update=2,
            max_ms=1000,
            max_decisions=2,
            epochs=1,
            workers=1,
            seed=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with (
                patch(
                    "rl.on_policy_run.ProcessPoolExecutor",
                    return_value=_InlinePool(),
                ),
                patch(
                    "rl.on_policy_run.evaluate_checkpoint",
                    side_effect=evaluation,
                ),
                self.assertRaisesRegex(RuntimeError, "stop before games"),
            ):
                train_run(
                    None,
                    out,
                    [300],
                    [8],
                    config,
                    algorithm="ppo-gae-graph-v1",
                    rollout_job=stop,
                    update_policy=update_policy,
                    write_checkpoint=write_checkpoint,
                    use_reference=False,
                    optimizer_resume=True,
                    from_scratch=True,
                    simulator="csim",
                )
            loaded, meta = load_policy(out / "source.pt")
            self.assertEqual(meta["rules_preset"], "mini-metro-env")
            torch.manual_seed(5)
            expected = kaiming_uniform_policy()
            self.assertTrue(
                torch.equal(loaded.embed_station.weight, expected.embed_station.weight)
            )
            self.assertTrue(
                torch.equal(loaded.value[0].weight, expected.value[0].weight)
            )
            manifest = json.loads((out / "run.json").read_text())
            self.assertEqual(manifest["initial_checkpoint"], "kaiming-uniform")
            self.assertEqual(manifest["rules_preset"], "mini-metro-env")
            self.assertNotIn("reference_checkpoint", manifest)
            self.assertFalse((out / "reference.pt").exists())
            self.assertTrue((out / "initial.pt").is_file())

    def test_from_scratch_refuses_a_checkpoint_and_a_reference(self):
        from rl.ppo import PPOConfig, train_run

        config = PPOConfig(updates=1, workers=1)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with self.assertRaises(ValueError) as checkpoint:
                train_run(
                    Path(directory) / "bc.pt",
                    out,
                    [300],
                    [8],
                    config,
                    from_scratch=True,
                )
            self.assertIn("bc.pt", str(checkpoint.exception))
            self.assertIn("Omit", str(checkpoint.exception))
            with self.assertRaises(ValueError) as reference:
                train_run(
                    None,
                    out,
                    [300],
                    [8],
                    config,
                    from_scratch=True,
                    reference_checkpoint=Path(directory) / "sol.pt",
                )
            self.assertIn("behaviour-cloning", str(reference.exception))


class FromScratchCliTest(unittest.TestCase):
    def test_cli_requires_one_start_and_passes_from_scratch(self):
        from scripts.train_ppo import main

        calls = []

        def fake_train_run(checkpoint, out, seeds, validation, config, **kwargs):
            calls.append(
                (checkpoint, kwargs.get("from_scratch"), kwargs.get("simulator"))
            )
            raise RuntimeError("stop before games")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(missing):
                    main(
                        [
                            "--out",
                            str(root / "missing"),
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertIn("behaviour-cloning checkpoint", missing.getvalue())
            self.assertIn("--from-scratch", missing.getvalue())
            both = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(both):
                    main(
                        [
                            str(root / "bc.pt"),
                            "--from-scratch",
                            "--out",
                            str(root / "both"),
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertIn("bc.pt", both.getvalue())
            resumed = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(resumed):
                    main(
                        [
                            "--from-scratch",
                            "--resume",
                            "--out",
                            str(root / "resume"),
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertIn("--resume", resumed.getvalue())
            with patch("rl.ppo.train_run", fake_train_run):
                with self.assertRaisesRegex(RuntimeError, "stop before games"):
                    main(
                        [
                            "--from-scratch",
                            "--out",
                            str(root / "fresh"),
                            "--csim",
                            "--target-kl",
                            "0",
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertEqual(calls, [(None, True, "csim")])
