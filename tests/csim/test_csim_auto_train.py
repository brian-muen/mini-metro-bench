"""The C world's mini-metro-env gives a new line a free train, as the Python env does."""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
for entry in (os.path.join(ROOT, "src"), os.path.join(ROOT, "csim")):
    sys.path.insert(0, entry)

from csim_env import CsimEnv  # noqa: E402

from env import MiniMetroEnv  # noqa: E402

CREATE = {"type": "create_path", "stations": [0, 1], "loop": False}


def free(env):
    return env._fleet()[1]


class CsimAutoTrainTest(unittest.TestCase):
    def test_c_matches_python_on_a_new_line(self):
        python = MiniMetroEnv(rules_preset="mini-metro-env", dt_ms=16)
        python.reset(seed=3)
        c = CsimEnv(rules_preset="mini-metro-env")
        c.reset(3)
        self.assertTrue(python.step(CREATE, dt_ms=0)[3]["action_ok"])
        self.assertTrue(c.step(CREATE)[3]["action_ok"])
        self.assertEqual(free(c), python.mediator.available_locomotives)
        self.assertEqual(c.rules_preset, "mini-metro-env")

    def test_mm12_world_still_needs_the_explicit_assignment(self):
        c = CsimEnv()
        c.reset(3)
        before = free(c)
        self.assertTrue(c.step(CREATE)[3]["action_ok"])
        self.assertEqual(free(c), before)
        self.assertEqual(c.rules_preset, "mm-current-12")

    def test_no_spare_locomotive_still_creates_the_line(self):
        c = CsimEnv(rules_preset="mini-metro-env")
        c.reset(3)
        c.step(CREATE)
        while free(c):
            self.assertTrue(
                c.step({"type": "assign_locomotive", "path_index": 0})[3]["action_ok"]
            )
        second = {"type": "create_path", "stations": [1, 2], "loop": False}
        self.assertTrue(c.step(second)[3]["action_ok"])
        self.assertEqual(free(c), 0)

    def test_an_unknown_preset_names_the_valid_ones(self):
        with self.assertRaisesRegex(ValueError, "mm-current-12.*mini-metro-env"):
            CsimEnv(rules_preset="mm-current-11")

    def test_a_forked_world_keeps_the_rule(self):
        c = CsimEnv(rules_preset="mini-metro-env")
        c.reset(3)
        other = c.fork()
        self.assertEqual(other.rules_preset, "mini-metro-env")
        other.step(CREATE)
        self.assertEqual(free(other), free(c) - 1)


if __name__ == "__main__":
    unittest.main()
