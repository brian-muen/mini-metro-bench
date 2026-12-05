"""mini-metro-env: a new line gets a free train at once."""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from env import MiniMetroEnv  # noqa: E402
from rules_presets import RULES_PRESETS, resolve_rules_preset  # noqa: E402

CREATE = {"type": "create_path", "stations": [0, 1], "loop": False}


def started(preset):
    env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
    env.reset(seed=0)
    return env


class AutoTrainOnCreateTest(unittest.TestCase):
    def test_a_new_line_gets_a_train_under_mini_metro_env_only(self):
        with_rule = started("mini-metro-env")
        without = started("mm-current-12")
        for env in (with_rule, without):
            self.assertTrue(env.step(CREATE, dt_ms=0)[3]["action_ok"])
        self.assertEqual(len(with_rule.mediator.paths[0].metros), 1)
        self.assertEqual(len(with_rule.mediator.metros), 1)
        self.assertEqual(len(without.mediator.paths[0].metros), 0)

    def test_the_ruleset_flag_is_what_turns_it_on(self):
        self.assertTrue(RULES_PRESETS["mini-metro-env"].ruleset.auto_assign_on_create)
        for name, preset in RULES_PRESETS.items():
            if name != "mini-metro-env":
                self.assertFalse(preset.ruleset.auto_assign_on_create, name)

    def test_without_a_free_locomotive_the_line_is_still_created(self):
        env = started("mini-metro-env")
        env.step(CREATE, dt_ms=0)
        free = env.mediator.available_locomotives
        for _ in range(free):
            self.assertTrue(
                env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)[3][
                    "action_ok"
                ]
            )
        self.assertEqual(env.mediator.available_locomotives, 0)
        second = {"type": "create_path", "stations": [1, 2], "loop": False}
        self.assertTrue(env.step(second, dt_ms=0)[3]["action_ok"])
        self.assertEqual(len(env.mediator.paths), 2)
        self.assertEqual(len(env.mediator.paths[1].metros), 0)

    def test_a_rejected_create_adds_no_train(self):
        env = started("mini-metro-env")
        bad = {"type": "create_path", "stations": [0, 0], "loop": False}
        self.assertFalse(env.step(bad, dt_ms=0)[3]["action_ok"])
        self.assertEqual(len(env.mediator.metros), 0)

    def test_replacing_a_line_adds_no_extra_train(self):
        env = started("mini-metro-env")
        env.step(CREATE, dt_ms=0)
        replace = {
            "type": "replace_path",
            "path_index": 0,
            "stations": [0, 1, 2],
            "loop": False,
        }
        self.assertTrue(env.step(replace, dt_ms=0)[3]["action_ok"])
        self.assertEqual(len(env.mediator.paths[0].metros), 1)

    def test_a_recorded_game_replays(self):
        from harness.records.recorder import RecordingEnv
        from harness.records.replay import verify_record

        env = RecordingEnv(MiniMetroEnv(rules_preset="mini-metro-env", dt_ms=16))
        env.reset(seed=0)
        env.step(CREATE, dt_ms=0)
        for _ in range(200):
            env.step_noop(16)
        self.assertTrue(verify_record(env.record()).ok)
        self.assertEqual(len(env.mediator.paths[0].metros), 1)

    def test_the_newest_preset_is_mini_metro_env(self):
        self.assertEqual(list(RULES_PRESETS)[-1], "mini-metro-env")
        self.assertNotIn("mm-current-13", RULES_PRESETS)

    def test_old_mm_current_13_records_still_load_and_replay(self):
        # Records made before the rename store "mm-current-13", and their state digests
        # hash the ruleset name, so the old name must resolve to the old ruleset name.
        from harness.records.recorder import RecordingEnv
        from harness.records.replay import verify_record

        legacy = resolve_rules_preset("mm-current-13")
        self.assertEqual(legacy.ruleset.name, "mm-current-13")
        self.assertTrue(legacy.ruleset.auto_assign_on_create)
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-13", dt_ms=16))
        env.reset(seed=0)
        env.step(CREATE, dt_ms=0)
        for _ in range(50):
            env.step_noop(16)
        record = env.record()
        self.assertEqual(record.rules_preset, "mm-current-13")
        self.assertTrue(verify_record(record).ok)


if __name__ == "__main__":
    unittest.main()
