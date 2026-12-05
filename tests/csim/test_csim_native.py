"""The standalone C environment owns reset, spawning, offers and random state."""

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "csim"))
from csim_env import CsimEnv


class TestNativeEnvironment(unittest.TestCase):
    def test_reset_and_time_advance_need_no_python_game_modules(self):
        root = Path(__file__).resolve().parents[2]
        code = """
import builtins, sys
sys.path.insert(0, "csim")
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name in {"env", "london_world", "london_demand", "offers", "config", "pygame"}:
        raise AssertionError("Python game dependency: " + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from csim_env import CsimEnv
world = CsimEnv()
try:
    state = world.reset(300)["structured"]
    assert state["simulator_revision"] == "csim-london-v1"
    assert len(state["stations"]) == 3
    world.coast(10000, 0)
finally:
    world.close()
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_seeded_worlds_and_forks_are_independent_and_deterministic(self):
        first, second, different = CsimEnv(), CsimEnv(), CsimEnv()
        child = None
        try:
            self.assertEqual(first.reset(300), second.reset(300))
            self.assertNotEqual(first.observe(), different.reset(301))
            child = first.fork()
            first.coast(30000, 0)
            child.coast(30000, 0)
            self.assertEqual(first.observe(), child.observe())
            self.assertNotEqual(first.observe(), second.observe())
        finally:
            for world in (first, second, different, child):
                if world is not None:
                    world.close()

    def test_native_offers_and_demand_advance_without_callbacks(self):
        env = CsimEnv()
        try:
            env.reset(300)
            env.lib.csim_set_week_steps(env.world, 60)
            env.coast(2000, 0)
            state = env.observe()["structured"]
            self.assertTrue(state["weekly"]["pending"])
            self.assertEqual(state["fleet"]["locomotives_total"], 4)
            self.assertTrue(state["weekly"]["offers"])
            before = env.observe()
            self.assertFalse(
                env.step({"type": "choose_offer", "offer_index": 99})[3]["action_ok"]
            )
            self.assertEqual(before, env.observe())
            self.assertTrue(
                env.step({"type": "choose_offer", "offer_index": 0})[3]["action_ok"]
            )
            self.assertFalse(env.observe()["structured"]["weekly"]["pending"])
        finally:
            env.close()
