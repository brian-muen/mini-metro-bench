"""Exercise PPO orchestration against real sampled games and saved checkpoints."""

import concurrent.futures
import contextlib
import importlib.util
import io
import json
import pickle
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None


class InlinePool:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, function, jobs):
        return map(function, jobs)

    def submit(self, function, *args, **kwargs):
        future = concurrent.futures.Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


class _WeightProbe:
    def summary(self):
        return {
            "deliveries": 1,
            "decisions": 1,
            "rejected": 0,
            "time_ms": 1000,
            "game_over": True,
            "termination": "game_over",
        }


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestStaleOverlap(unittest.TestCase):
    def test_next_group_samples_the_weights_from_before_adam(self):
        import torch

        from rl.ppo import train_run

        seen = []

        def fake_rollout(job):
            weight = torch.load(job[0], weights_only=True)["state_dict"][
                "value.0.weight"
            ]
            seen.append(weight.clone())
            return pickle.dumps(_WeightProbe())

        def fake_update(policy, *_args, **_kwargs):
            with torch.no_grad():
                policy.value[0].weight.add_(1)
            return {"optimizer_steps": 1, "decisions": 1}

        def evaluation(job):
            return {
                "seed": job[1],
                "deliveries": 1,
                "game_over": True,
                "stalled": False,
            }

        def run(out, **overrides):
            with (
                patch(
                    "rl.on_policy_run.ProcessPoolExecutor",
                    return_value=InlinePool(),
                ),
                patch(
                    "rl.on_policy_run.evaluate_checkpoint",
                    side_effect=evaluation,
                ),
                patch(
                    "rl.ppo_rollout.rollout_job",
                    side_effect=fake_rollout,
                ),
                patch("rl.ppo.update_policy", side_effect=fake_update),
            ):
                train_run(
                    checkpoint,
                    out,
                    [3, 4],
                    [8],
                    _config(updates=2, games_per_update=1, epochs=1, **overrides),
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(root)
            run(root / "overlap")
            self.assertEqual(len(seen), 3)
            self.assertTrue(torch.equal(seen[0], seen[1]))
            self.assertTrue(torch.equal(seen[2], seen[0] + 1))
            rows = [
                json.loads(line)
                for line in (root / "overlap" / "metrics.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual([row["stale_updates"] for row in rows], [0, 1])
            overlap = root / "overlap"
            self.assertTrue((overlap / "stale-003.pkl").is_file())
            self.assertTrue((overlap / "old-003.pt").is_file())
            for name in (
                "stale-001.pkl",
                "stale-002.pkl",
                "old-001.pt",
                "old-002.pt",
            ):
                self.assertFalse(
                    (overlap / name).exists(),
                    f"{name} is still on disk after the update that trained it",
                )
            seen.clear()
            run(root / "waited", stale_overlap=False)
            self.assertEqual(len(seen), 2)
            self.assertTrue(torch.equal(seen[1], seen[0] + 1))
            waited = [
                json.loads(line)
                for line in (root / "waited" / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertNotIn("stale_updates", waited[0])
            waited_dir = root / "waited"
            self.assertEqual(list(waited_dir.glob("old-*.pt")), [])
            self.assertEqual(list(waited_dir.glob("stale-*.pkl")), [])


class TestTrainingMapSeed(unittest.TestCase):
    def test_later_updates_take_a_new_training_group_map(self):
        from rl.on_policy_run import training_map_seed

        seeds = list(range(300, 308))
        self.assertEqual(
            [training_map_seed(update, seeds) for update in range(1, 9)], seeds
        )
        self.assertEqual(training_map_seed(9, seeds), 310)
        self.assertEqual(training_map_seed(33, seeds), 340)
        got = [training_map_seed(update, seeds) for update in range(1, 401)]
        self.assertEqual(len(got), len(set(got)))
        self.assertTrue(all(seed % 10 < 8 for seed in got))

    def test_update_index_must_be_a_positive_integer(self):
        from rl.on_policy_run import training_map_seed

        with self.assertRaisesRegex(ValueError, "positive integer"):
            training_map_seed(0, [300])


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestOnPolicyRun(unittest.TestCase):
    def test_collection_metrics_distinguish_caps_and_rejections(self):
        from rl.on_policy_run import collection_metrics

        rows = [
            dict(
                decisions=4,
                rejected=1,
                time_ms=60000,
                game_over=False,
                termination="decision_cap",
            ),
            dict(
                decisions=6,
                rejected=1,
                time_ms=120000,
                game_over=True,
                termination="game_over",
            ),
        ]
        metrics = collection_metrics(rows)
        self.assertEqual(metrics["rejection_fraction"], 0.2)
        self.assertEqual(metrics["mean_simulated_minutes"], 1.5)
        self.assertEqual(metrics["mean_decisions"], 5)
        self.assertEqual(metrics["decision_cap_games"], 1)
        self.assertEqual(metrics["game_over_games"], 1)
        self.assertEqual(metrics["time_cap_games"], 0)

    def test_ppo_run_collects_updates_and_writes_compatible_checkpoints(self):
        import torch

        from rl.model import EditPolicy
        from rl.ppo import PPOConfig, train_run
        from rl.training import CHECKPOINT_FORMAT, TrainConfig, load_policy

        config = PPOConfig(
            updates=1,
            games_per_update=2,
            max_ms=1000,
            max_decisions=8,
            epochs=1,
            workers=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "bc.pt"
            out = root / "ppo"
            torch.save(
                {
                    "format": CHECKPOINT_FORMAT,
                    "config": json.dumps(asdict(TrainConfig(hidden=16, layers=1))),
                    "rules_preset": "mm-current-6",
                    "corpus_digest": "test",
                    "metrics": "{}",
                    "state_dict": EditPolicy(hidden=16, layers=1).state_dict(),
                },
                checkpoint,
            )

            def evaluation(job):
                if Path(job[0]).name == "last.pt":
                    self.assertIn("value_loss", telemetry.call_args.args[0])
                return {
                    "seed": job[1],
                    "deliveries": 10,
                    "game_over": True,
                    "stalled": False,
                }

            with (
                patch("rl.on_policy_run.log_metrics") as telemetry,
                patch("rl.on_policy_run.log_summary") as summary,
                patch(
                    "rl.on_policy_run.ProcessPoolExecutor",
                    return_value=InlinePool(),
                ),
                patch(
                    "rl.on_policy_run.evaluate_checkpoint",
                    side_effect=evaluation,
                ),
            ):
                result = train_run(checkpoint, out, [3, 4], [8], config)
            self.assertEqual([c.args[1] for c in telemetry.call_args_list], [0, 1, 1])
            self.assertIn("validation", telemetry.call_args.args[0])
            self.assertEqual(summary.call_args.args[0]["selection"]["best_update"], 0)
            self.assertTrue(
                summary.call_args.args[0]["selection"]["selected_is_initial"]
            )
            self.assertEqual(result["phase"], "complete")
            self.assertEqual(result["algorithm"], "ppo-gae-graph-v1")
            payload = torch.load(out / "last.pt", weights_only=True)
            self.assertIn("ppo", payload)
            self.assertNotIn("grpo", payload)
            loaded, _ = load_policy(out / "last.pt")
            self.assertEqual(loaded.hidden, 16)
            rows = [
                json.loads(line)
                for line in (out / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 1)
            self.assertGreater(rows[0]["optimizer_steps"], 0)
            self.assertTrue((out / "source.pt").exists())
            self.assertFalse((out / "reference.pt").exists())
            resume_state = torch.load(out / "resume.pt", weights_only=True)
            self.assertEqual(resume_state["format"], "ppo-optimizer-resume-v1")
            self.assertEqual(resume_state["completed_update"], 1)
            self.assertEqual(resume_state["next_update"], 2)
            self.assertEqual(resume_state["optimizer"]["format"], "muon-adam-v1")
            self.assertEqual(rows[0]["learning_rate"], 1e-4)
            self.assertIn("torch_rng_state", resume_state)


def _checkpoint(root):
    import torch

    from rl.model import EditPolicy
    from rl.training import CHECKPOINT_FORMAT, TrainConfig

    path = root / "bc.pt"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "config": json.dumps(asdict(TrainConfig(hidden=16, layers=1))),
            "rules_preset": "mm-current-6",
            "corpus_digest": "test",
            "metrics": "{}",
            "state_dict": EditPolicy(hidden=16, layers=1).state_dict(),
        },
        path,
    )
    return path


def _config(**overrides):
    from rl.ppo import PPOConfig

    values = dict(
        games_per_update=2,
        max_ms=1000,
        max_decisions=8,
        epochs=1,
        workers=1,
        eval_every=1,
    )
    values.update(overrides)
    return PPOConfig(**values)


def _run(checkpoint, out, config, *, resume=False, reference_checkpoint=None):
    import torch

    from rl.ppo import train_run

    def evaluation(job):
        payload = torch.load(job[0], map_location="cpu", weights_only=True)
        update = json.loads(payload["metrics"])["update"]
        deliveries = 50 if update == 1 else 20 if update > 1 else 10
        return {
            "seed": job[1],
            "deliveries": deliveries,
            "game_over": True,
            "stalled": False,
        }

    with (
        patch(
            "rl.on_policy_run.ProcessPoolExecutor",
            return_value=InlinePool(),
        ),
        patch(
            "rl.on_policy_run.evaluate_checkpoint",
            side_effect=evaluation,
        ),
    ):
        return train_run(
            checkpoint,
            out,
            [3, 4],
            [8],
            config,
            resume=resume,
            reference_checkpoint=reference_checkpoint,
        )


def _equal(testcase, left, right):
    import torch

    if torch.is_tensor(left):
        testcase.assertTrue(torch.equal(left, right))
        return
    if isinstance(left, dict):
        testcase.assertEqual(set(left), set(right))
        for key in left:
            _equal(testcase, left[key], right[key])
        return
    if isinstance(left, list):
        testcase.assertEqual(len(left), len(right))
        for item, other in zip(left, right):
            _equal(testcase, item, other)
        return
    testcase.assertEqual(left, right)


def _optimizer_step(path):
    import torch

    optimizer = torch.load(path, weights_only=True)["optimizer"]
    if optimizer.get("format") == "muon-adam-v1":
        state = optimizer["adamw"]["state"]
    else:
        state = optimizer["state"]
    steps = []
    for slot in state.values():
        step = slot["step"]
        steps.append(int(step.item()) if torch.is_tensor(step) else int(step))
    return max(steps)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestPPOResume(unittest.TestCase):
    def test_legacy_resume_omits_default_learning_device(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(root)
            out = root / "legacy"
            _run(checkpoint, out, _config(updates=1))
            saved = torch.load(out / "resume.pt", weights_only=True)
            del saved["config"]["device"]
            torch.save(saved, out / "resume.pt")
            manifest = json.loads((out / "run.json").read_text())
            del manifest["config"]["device"]
            (out / "run.json").write_text(json.dumps(manifest))
            _run(None, out, _config(updates=2), resume=True)
            self.assertEqual(
                torch.load(out / "resume.pt", weights_only=True)["config"]["device"],
                "cpu",
            )

    def test_resumed_update_matches_an_uninterrupted_run(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(root)
            full = root / "full"
            part = root / "part"
            _run(checkpoint, full, _config(updates=2))
            _run(checkpoint, part, _config(updates=1))
            initial = (part / "initial.pt").read_bytes()
            selected = (part / "best.pt").read_bytes()
            _run(None, part, _config(updates=2), resume=True)
            self.assertEqual((part / "initial.pt").read_bytes(), initial)
            self.assertEqual((part / "best.pt").read_bytes(), selected)
            full_last = torch.load(full / "last.pt", weights_only=True)
            part_last = torch.load(part / "last.pt", weights_only=True)
            _equal(self, full_last["state_dict"], part_last["state_dict"])
            full_resume = torch.load(full / "resume.pt", weights_only=True)
            part_resume = torch.load(part / "resume.pt", weights_only=True)
            for key in (
                "state_dict",
                "optimizer",
                "torch_rng_state",
                "completed_update",
                "next_update",
                "best_update",
                "best_validation_mean",
                "metrics_line",
            ):
                _equal(self, full_resume[key], part_resume[key])
            self.assertEqual(part_resume["best_update"], 1)
            self.assertEqual(part_resume["next_update"], 3)
            full_log = [
                json.loads(line)
                for line in (full / "metrics.jsonl").read_text().splitlines()
            ]
            part_log = [
                json.loads(line)
                for line in (part / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(full_log, part_log)
            self.assertEqual(
                json.loads((part / "run.json").read_text())["resumed_from_update"], 1
            )

    def test_resume_repairs_a_metrics_line_lost_after_the_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            _run(_checkpoint(root), out, _config(updates=1))
            saved = __import__("torch").load(out / "resume.pt", weights_only=True)
            log = out / "metrics.jsonl"
            original = log.read_text()
            self.assertEqual(original, saved["metrics_line"] + "\n")
            log.write_text("")
            from rl.optimizer_resume import align_metrics_log

            align_metrics_log(log, saved["completed_update"], saved["metrics_line"])
            self.assertEqual(log.read_text(), original)

    def test_resume_rejects_a_changed_learning_rate_and_a_replaced_best(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            _run(_checkpoint(root), out, _config(updates=1))
            with self.assertRaises(ValueError) as changed:
                _run(
                    None,
                    out,
                    replace(_config(updates=2), learning_rate=2e-4),
                    resume=True,
                )
            self.assertIn("learning_rate", str(changed.exception))
            self.assertIn(
                "change only --updates or --eval-every", str(changed.exception)
            )
            manifest_path = out / "run.json"
            manifest_text = manifest_path.read_text()
            manifest = json.loads(manifest_text)
            manifest["training_seeds"] = [3, 5]
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError) as disagreed:
                _run(None, out, _config(updates=2), resume=True)
            self.assertIn("training seeds", str(disagreed.exception))
            self.assertIn("disagree", str(disagreed.exception))
            manifest_path.write_text(manifest_text)
            best = out / "best.pt"
            selection = out / "selection-001.pt"
            for path in (best, selection):
                data = bytearray(path.read_bytes())
                data[-1] ^= 0xFF
                path.write_bytes(data)
            with self.assertRaises(ValueError) as replaced:
                _run(None, out, _config(updates=2), resume=True)
            self.assertIn("selection-001.pt", str(replaced.exception))
            self.assertIn("selection history", str(replaced.exception))

    def test_resume_accepts_a_wider_validation_interval(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            _run(_checkpoint(root), out, _config(updates=1, eval_every=1))
            _run(None, out, _config(updates=2, eval_every=4), resume=True)
            saved = torch.load(out / "resume.pt", weights_only=True)
            self.assertEqual(saved["config"]["eval_every"], 4)
            self.assertEqual(saved["completed_update"], 2)
            manifest = json.loads((out / "run.json").read_text())
            self.assertEqual(manifest["config"]["eval_every"], 4)

    def test_resume_rejects_a_source_change_unless_accepted(self):
        from rl.optimizer_resume import load_resume

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            _run(_checkpoint(root), out, _config(updates=1))
            saved = __import__("torch").load(out / "resume.pt", weights_only=True)
            kwargs = dict(
                out=out,
                config=_config(updates=2),
                algorithm=saved["algorithm"],
                training_seeds=saved["training_seeds"],
                validation_seeds=saved["validation_seeds"],
                runtime_sha256="0" * 64,
            )
            with self.assertRaisesRegex(ValueError, "accept-source-change"):
                load_resume(out / "resume.pt", **kwargs)
            loaded = load_resume(out / "resume.pt", **kwargs, accept_source_change=True)
            self.assertEqual(loaded["completed_update"], 1)

    def test_resume_restores_best_from_the_selection_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            _run(_checkpoint(root), out, _config(updates=1))
            best = out / "best.pt"
            original = best.read_bytes()
            self.assertEqual((out / "selection-001.pt").read_bytes(), original)
            data = bytearray(original)
            data[-1] ^= 0xFF
            best.write_bytes(data)
            result = _run(None, out, _config(updates=2), resume=True)
            self.assertEqual(best.read_bytes(), original)
            self.assertEqual(result["best_update"], 1)

    def test_last_pt_starts_a_new_adam(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(root)
            continued = root / "continued"
            _run(checkpoint, continued, _config(updates=2))
            fresh = root / "fresh"
            _run(continued / "last.pt", fresh, _config(updates=1))
            self.assertLess(
                _optimizer_step(fresh / "resume.pt"),
                _optimizer_step(continued / "resume.pt"),
            )

    def test_resume_requires_a_completed_update(self):
        from rl.ppo import train_run

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "empty"
            out.mkdir()
            (out / "last.pt").write_bytes(b"weights only")
            with self.assertRaises(ValueError) as missing:
                train_run(None, out, [3, 4], [8], _config(updates=2), resume=True)
            self.assertIn("resume.pt", str(missing.exception))
            self.assertIn("best.pt", str(missing.exception))
            self.assertIn("new Adam", str(missing.exception))

    def test_metrics_log_refuses_a_partial_or_gapped_line(self):
        from rl.optimizer_resume import align_metrics_log

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"update": 1}')
            with self.assertRaises(ValueError) as partial:
                align_metrics_log(path, 1, '{"update": 1}')
            self.assertIn(str(path), str(partial.exception))
            self.assertIn("partial", str(partial.exception))
            path.write_text('{"update": 1}\n')
            with self.assertRaises(ValueError) as gap:
                align_metrics_log(path, 3, '{"update": 3}')
            self.assertIn("disagree", str(gap.exception))

    def test_cli_resume_does_not_accept_a_checkpoint(self):
        from scripts.train_ppo import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            err = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(err):
                    main(
                        [
                            str(root / "bc.pt"),
                            "--out",
                            str(root / "run"),
                            "--resume",
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertIn("best.pt", err.getvalue())
            self.assertIn("new Adam", err.getvalue())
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

    def test_tether_keeps_the_frozen_reference_and_decays_after_resume(self):
        import hashlib

        import torch

        from rl.model import EditPolicy
        from rl.training import CHECKPOINT_FORMAT, TrainConfig

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(root)
            reference = root / "sol.pt"
            payload = torch.load(checkpoint, weights_only=True)
            payload["state_dict"]["value.0.weight"].add_(1)
            torch.save(payload, reference)
            out = root / "tether"
            config = _config(
                updates=1, reference_kl_coef=0.2, reference_kl_decay=0.9995
            )
            _run(checkpoint, out, config, reference_checkpoint=reference)
            self.assertEqual((out / "source.pt").read_bytes(), checkpoint.read_bytes())
            self.assertEqual(
                (out / "reference.pt").read_bytes(), reference.read_bytes()
            )
            rows = [
                json.loads(line)
                for line in (out / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(rows[0]["reference_kl_coef"], 0.2)
            manifest = json.loads((out / "run.json").read_text())
            self.assertEqual(
                manifest["reference_sha256"],
                hashlib.sha256(reference.read_bytes()).hexdigest(),
            )
            _run(
                None,
                out,
                _config(updates=2, reference_kl_coef=0.2, reference_kl_decay=0.9995),
                resume=True,
            )
            rows = [
                json.loads(line)
                for line in (out / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertAlmostEqual(rows[1]["reference_kl_coef"], 0.2 * 0.9995)
            self.assertEqual(
                (out / "reference.pt").read_bytes(), reference.read_bytes()
            )

            mismatched = root / "other.pt"
            torch.save(
                {
                    "format": CHECKPOINT_FORMAT,
                    "config": json.dumps(asdict(TrainConfig(hidden=16, layers=1))),
                    "rules_preset": "mm-current-6",
                    "corpus_digest": "test",
                    "metrics": "{}",
                    "state_dict": EditPolicy(hidden=16, layers=1).state_dict(),
                },
                mismatched,
            )
            with self.assertRaisesRegex(ValueError, "differ"):
                _run(
                    checkpoint,
                    root / "rejected",
                    config,
                    reference_checkpoint=mismatched,
                )
            self.assertFalse((root / "rejected").exists())


def _grpo_config(**overrides):
    from rl.grpo_training import GRPOConfig

    values = dict(
        group_size=2,
        max_ms=1000,
        max_decisions=8,
        epochs=1,
        workers=1,
        eval_every=1,
        batch_size=4,
    )
    values.update(overrides)
    return GRPOConfig(**values)


def _grpo_run(checkpoint, out, config, *, resume=False):
    import torch

    from rl.grpo_training import train_run

    def evaluation(job):
        payload = torch.load(job[0], map_location="cpu", weights_only=True)
        update = json.loads(payload["metrics"])["update"]
        deliveries = 50 if update == 1 else 20 if update > 1 else 10
        return {
            "seed": job[1],
            "deliveries": deliveries,
            "game_over": True,
            "stalled": False,
        }

    with (
        patch(
            "rl.on_policy_run.ProcessPoolExecutor",
            return_value=InlinePool(),
        ),
        patch(
            "rl.on_policy_run.evaluate_checkpoint",
            side_effect=evaluation,
        ),
    ):
        return train_run(
            checkpoint,
            out,
            [3, 4],
            [8],
            config,
            resume=resume,
        )


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestGRPOResume(unittest.TestCase):
    def test_resumed_update_matches_an_uninterrupted_run(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(root)
            full = root / "full"
            part = root / "part"
            _grpo_run(checkpoint, full, _grpo_config(updates=2))
            _grpo_run(checkpoint, part, _grpo_config(updates=1))
            self.assertEqual((part / "source.pt").read_bytes(), checkpoint.read_bytes())
            self.assertEqual(
                (part / "reference.pt").read_bytes(), checkpoint.read_bytes()
            )
            _grpo_run(None, part, _grpo_config(updates=2), resume=True)
            self.assertEqual(
                (part / "reference.pt").read_bytes(), checkpoint.read_bytes()
            )
            full_last = torch.load(full / "last.pt", weights_only=True)
            part_last = torch.load(part / "last.pt", weights_only=True)
            _equal(self, full_last["state_dict"], part_last["state_dict"])
            full_resume = torch.load(full / "resume.pt", weights_only=True)
            part_resume = torch.load(part / "resume.pt", weights_only=True)
            for key in (
                "state_dict",
                "optimizer",
                "torch_rng_state",
                "completed_update",
                "next_update",
                "best_update",
                "best_validation_mean",
                "metrics_line",
            ):
                _equal(self, full_resume[key], part_resume[key])
            self.assertEqual(part_resume["algorithm"], "grpo-outcome-graph-v1")
            self.assertEqual(part_resume["completed_update"], 2)
            self.assertGreater(_optimizer_step(part / "resume.pt"), 0)

    def test_cli_resume_does_not_accept_a_checkpoint(self):
        from scripts.train_grpo import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            err = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(err):
                    main(
                        [
                            str(root / "bc.pt"),
                            "--out",
                            str(root / "run"),
                            "--resume",
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertIn("best.pt", err.getvalue())
            self.assertIn("new Adam", err.getvalue())
            bare = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(bare):
                    main(
                        [
                            "--out",
                            str(root / "missing"),
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertIn("behaviour-cloning checkpoint", bare.getvalue())

    def test_grpo_commands_collate_the_whole_group(self):
        from scripts.bench_update import main as bench_main
        from scripts.train_grpo import main as train_main

        def capture_grpo(calls):
            def fake(**kwargs):
                calls.append(kwargs)
                raise RuntimeError("stop before games")

            return fake

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_calls = []
            with patch(
                "rl.grpo_training.GRPOConfig",
                capture_grpo(train_calls),
            ):
                with self.assertRaisesRegex(RuntimeError, "stop before games"):
                    train_main(
                        [
                            str(root / "bc.pt"),
                            "--out",
                            str(root / "run"),
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertTrue(train_calls[0]["whole_group_batch"])
            chunked = []
            with patch(
                "rl.grpo_training.GRPOConfig",
                capture_grpo(chunked),
            ):
                with self.assertRaisesRegex(RuntimeError, "stop before games"):
                    train_main(
                        [
                            str(root / "bc.pt"),
                            "--out",
                            str(root / "chunked"),
                            "--no-whole-group-batch",
                            "--wandb-mode",
                            "disabled",
                        ]
                    )
            self.assertFalse(chunked[0]["whole_group_batch"])
            bench_calls = []
            with patch(
                "scripts.bench_update.GRPOConfig",
                capture_grpo(bench_calls),
            ):
                with self.assertRaisesRegex(RuntimeError, "stop before games"):
                    bench_main(
                        [
                            str(root / "bc.pt"),
                            "--out",
                            str(root / "bench"),
                        ]
                    )
            self.assertTrue(bench_calls[0]["whole_group_batch"])
