"""Native C graph + step parity for move_train edits and mini-metro-env."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
for entry in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "csim")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestCsimMoveTrain(unittest.TestCase):
    def test_native_graph_matches_python_graph_with_move_train_and_mid_motion(self):
        import torch
        from csim_env import CsimEnv
        from csim_graph import graph_action

        from rl.graph import build_graph

        env = CsimEnv("mini-metro-env")
        try:
            env.reset(39)
            self.assertTrue(
                env.step(
                    {"type": "create_path", "stations": [0, 1, 2], "loop": False},
                    observe=False,
                )[3]["action_ok"]
            )
            env.coast(60_000, 0)
            env.coast(60_000, 0)
            self.assertTrue(
                env.step(
                    {"type": "create_path", "stations": [0, 3], "loop": False},
                    observe=False,
                )[3]["action_ok"]
            )
            env.coast(3_333, 0)  # trains are mid-hop

            g_c = env.graph()
            g_py = build_graph(env.observe()["structured"])
            self.assertEqual(list(g_c.candidates), list(g_py.candidates))
            kinds = {e.kind for e in g_c.candidates}
            self.assertIn("move_train", kinds)
            self.assertNotIn("unassign_locomotive", kinds)
            self.assertNotIn("cancel_unassignment", kinds)
            self.assertNotIn("detach_carriage", kinds)

            for field in (
                "stations",
                "lines",
                "global_features",
                "edge_index",
                "edge_features",
                "membership",
                "candidate_kind",
                "candidate_slots",
                "candidate_scalars",
                "candidate_offer",
            ):
                tc = getattr(g_c, field)
                tp = getattr(g_py, field)
                self.assertEqual(tc.shape, tp.shape, field)
                if tc.is_floating_point():
                    self.assertLess((tc - tp).abs().max().item(), 1e-6, field)
                else:
                    self.assertTrue(torch.equal(tc, tp), field)

            # Execute a cross-line move_train edit and verify parity while queued.
            cross = next(
                e
                for e in g_c.candidates
                if e.kind == "move_train" and e.line != e.to_line
            )
            info = env.step(graph_action(g_c, cross), observe=False)[3]
            self.assertTrue(info["action_ok"], info)

            g_c_moving = env.graph()
            g_py_moving = build_graph(env.observe()["structured"])
            self.assertEqual(list(g_c_moving.candidates), list(g_py_moving.candidates))
            self.assertLess(
                len(g_c_moving.candidates),
                len(g_c.candidates),
                "train queued to move should no longer generate move_train edits",
            )
            self.assertLess(
                (g_c_moving.candidate_scalars - g_py_moving.candidate_scalars)
                .abs()
                .max()
                .item(),
                1e-6,
            )
        finally:
            env.close()

    def test_open_env_preserves_native_preset_and_repeated_graphs_stay_bound(self):
        from csim_rollout import open_env

        for seed in (39, 49, 69, 79, 89, 99):
            env = open_env("mini-metro-env")
            try:
                self.assertEqual(env.rules_preset, "mini-metro-env")
                env.reset(seed)
                before = env._fleet()[1]
                self.assertTrue(
                    env.step(
                        {"type": "create_path", "stations": [0, 1], "loop": False},
                        observe=False,
                    )[3]["action_ok"]
                )
                self.assertEqual(env._fleet()[1], before - 1)
                g = env.graph()
                self.assertGreater(len(g.candidates), 0)
            finally:
                env.close()

        fallback = open_env("mm-current-6")
        try:
            self.assertEqual(fallback.rules_preset, "mm-current-12")
        finally:
            fallback.close()


if __name__ == "__main__":
    unittest.main()
