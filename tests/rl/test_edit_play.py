"""The edit-policy play loop: acceptance fallback, waiting, weekly offers, records."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rl  # noqa: F401  (puts src/ on sys.path for the game modules)
from harness.records.replay import verify_record

HAS_TORCH = importlib.util.find_spec("torch") is not None
PRESET = "mm-current-6"


@unittest.skipUnless(HAS_TORCH, "torch is in requirements-rl-locked.txt")
class TestEditPlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rl import play as edit_play

        cls.play = edit_play

    def _ranker(self, gap_ms, shop_last=False):
        def rank(graph):
            order = list(range(len(graph.candidates)))
            if shop_last:  # keep trains running; choose offers only when forced
                kinds = [c.kind for c in graph.candidates]
                order.sort(
                    key=lambda i: (
                        kinds[i] != "assign_locomotive",
                        kinds[i] == "choose_offer",
                    )
                )
            return order, lambda index: gap_ms

        return rank

    def test_gap_bins_map_to_waits(self):
        self.assertEqual(self.play.gap_ms(0), 0)
        self.assertEqual(self.play.gap_ms(3), 5000)
        self.assertEqual(self.play.gap_ms(7), self.play.LAST_GAP_MS)

    def test_a_played_game_is_a_record_that_replays_exactly(self):
        result, env = self.play.play_game(
            self.play.random_ranker(1), 3, PRESET, max_ms=60_000
        )
        self.assertGreaterEqual(result.time_ms, 60_000)
        self.assertGreater(result.edits, 0)
        self.assertFalse(result.stalled)
        self.assertTrue(verify_record(env.record()).ok)

    def test_rejected_candidates_fall_back_to_waiting(self):
        bad = {"type": "assign_locomotive", "path_index": 99}
        with mock.patch.object(self.play, "edit_action", lambda edit, state: bad):
            result, _ = self.play.play_game(
                self._ranker(5000), 3, PRESET, max_ms=20_000
            )
        self.assertEqual(result.edits, 0)
        self.assertGreaterEqual(result.rejected, result.decisions)
        self.assertEqual(result.forced_waits, result.decisions)
        self.assertGreaterEqual(result.time_ms, 20_000)

    def test_back_to_back_edits_are_capped_per_turn(self):
        result, _ = self.play.play_game(self._ranker(0), 3, PRESET, max_ms=30_000)
        self.assertFalse(result.stalled)
        self.assertGreater(result.forced_waits, 0)
        self.assertGreaterEqual(result.time_ms, 30_000)

    def test_a_held_weekly_offer_is_always_chosen(self):
        result, env = self.play.play_game(
            self._ranker(5000, shop_last=True), 3, PRESET, max_ms=170_000
        )
        self.assertFalse(result.stalled)
        self.assertGreaterEqual(env.observe()["structured"]["weekly"]["week_index"], 1)
        self.assertGreaterEqual(result.edits_by_kind.get("choose_offer", 0), 1)

    def test_an_untrained_policy_plays(self):
        from rl.model import EditPolicy

        policy = EditPolicy(hidden=16, layers=1).eval()
        result, _ = self.play.play_game(
            self.play.policy_ranker(policy), 3, PRESET, max_ms=30_000
        )
        self.assertGreaterEqual(result.time_ms, 30_000)
        self.assertGreater(result.decisions, 0)


if __name__ == "__main__":
    unittest.main()
