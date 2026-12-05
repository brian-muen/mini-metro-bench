"""Fixed-horizon PPO collection keeps a living C city and replaces a dead one."""

import io
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch


def _fingerprint(graph):
    return (
        tuple(float(value) for value in graph.global_features.tolist()),
        tuple(graph.stations.shape),
        float(graph.stations.sum()),
        int(graph.candidate_kind.shape[0]),
    )


class HorizonSlotsTest(unittest.TestCase):
    def test_four_decisions_and_a_living_city_continues(self):
        from rl.horizon_slots import HorizonSlots
        from rl.kaiming_init import write_kaiming_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            write_kaiming_checkpoint(path, rules_preset="mm-current-12", seed=7)
            slots = HorizonSlots(1)
            try:
                slots.start(path, 1, 300, 11, 1_200_000, "mm-current-12")
                opened_rows = [pickle.loads(item) for item in slots.join()]
                slots.start(path, 1, 300, 11, 1_200_000, "mm-current-12")
                continued_rows = [pickle.loads(item) for item in slots.join()]
                slots.start(path, 4, 300, 11, 1_200_000, "mm-current-12")
                filled = [pickle.loads(item) for item in slots.join()]
            finally:
                slots.close()
        self.assertEqual(len(opened_rows), 1)
        opened = opened_rows[0].episode
        self.assertEqual(len(opened.steps), 1)
        self.assertEqual(opened.termination, "horizon")
        self.assertEqual(_fingerprint(opened.steps[0].graph)[0][0], 0.0)
        self.assertIsNone(opened.bootstrap_graph)
        self.assertEqual(len(continued_rows[0].episode.steps), 1)
        self.assertEqual(continued_rows[0].episode.seed, opened.seed)
        self.assertNotEqual(
            _fingerprint(continued_rows[0].episode.steps[0].graph),
            _fingerprint(opened.steps[0].graph),
        )
        self.assertEqual(sum(len(item.episode.steps) for item in filled), 4)

    def test_time_capped_living_fragments_bootstrap_the_critic(self):
        import torch

        from rl.horizon_slots import _fill
        from rl.model import EditPolicy

        torch.set_num_threads(1)
        policy = EditPolicy(hidden=16, layers=1)
        with torch.no_grad():
            for parameter in policy.value.parameters():
                parameter.zero_()
            policy.value[-1].bias.fill_(7.0)
        job = {
            "checkpoint": "unused",
            "decisions": 32,
            "preset": "mm-current-12",
            "sampling_seed": 11,
            "map_seed": 300,
            "max_ms": 34,
        }
        env = None
        try:
            with patch("rl.horizon_slots.load_policy", return_value=(policy, {})):
                env, _hand, rows = _fill(job, None, None)
            capped = [row for row in rows if row.episode.termination == "time_cap"]
            self.assertTrue(capped)
            self.assertTrue(all(not row.episode.game_over for row in capped))
            self.assertTrue(all(row.bootstrap_value == 7.0 for row in capped))
        finally:
            if env is not None:
                env.close()

    def test_default_is_whole_games_and_a_mismatch_names_both_counts(self):
        from rl.ppo import PPOConfig

        self.assertEqual(PPOConfig().decisions_per_game, 0)
        with self.assertRaises(ValueError) as error:
            PPOConfig(decisions_per_game=128, workers=1, games_per_update=4).validate()
        message = str(error.exception)
        self.assertIn("workers is 1", message)
        self.assertIn("games_per_update is 4", message)

    def test_cli_passes_decisions_per_game(self):
        from scripts.train_ppo import main

        seen = []

        def fake_train_run(_checkpoint, _out, _seeds, _validation, config, **_kwargs):
            seen.append(config.decisions_per_game)
            raise RuntimeError("stop before games")

        with tempfile.TemporaryDirectory() as directory:
            with patch("rl.ppo.train_run", fake_train_run):
                with self.assertRaisesRegex(RuntimeError, "stop before games"):
                    with redirect_stderr(io.StringIO()):
                        main(
                            [
                                "--from-scratch",
                                "--out",
                                str(Path(directory) / "fresh"),
                                "--csim",
                                "--decisions-per-game",
                                "128",
                                "--wandb-mode",
                                "disabled",
                            ]
                        )
        self.assertEqual(seen, [128])


if __name__ == "__main__":
    unittest.main()
