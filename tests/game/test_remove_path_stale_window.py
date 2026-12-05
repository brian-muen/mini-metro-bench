"""Line removal works through, and reports, the stale service-cache window.

When two Metros stop at one station, a later Metro can board an earlier one's
cached rider inside a tick, leaving a structurally valid but stale
``_station_service_action`` until the next tick (the GM-07b window). The strict
oracle-deriving ``_queue_state_is_canonical`` rejected that state, so
``remove_path`` silently kept the line while ``remove_path_by_index`` (and so the
``remove_path`` programmatic action) still reported success. Removal now opts into
the same ``allow_stale_bound`` tolerance the fleet and carriage operations use,
and the selector entry points report whether the line is actually gone.
"""

from __future__ import annotations

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from env import MiniMetroEnv
from fleet_management import _queue_state_is_canonical
from fleet_validation import service_cache_is_canonical
from tests.game.test_gm06c_carriage_stale_sibling import (
    _reach_stale_window,
    _stale_bound_metros,
)


def _rider_count(mediator) -> int:
    onboard = sum(len(metro.passengers) for metro in mediator.metros)
    waiting = sum(len(station.passengers) for station in mediator.stations)
    return onboard + waiting


class TestRemovalInStaleWindow(unittest.TestCase):
    def test_reachable_stale_window_removes_the_line(self) -> None:
        mediator = _reach_stale_window()
        self.assertTrue(_stale_bound_metros(mediator))
        self.assertFalse(_queue_state_is_canonical(mediator))
        path = mediator.paths[0]
        riders = _rider_count(mediator)
        delivered = mediator.deliveries

        self.assertTrue(mediator.remove_path_by_index(0))

        self.assertNotIn(path, mediator.paths)
        self.assertEqual(mediator.metros, [])
        # Every rider is conserved: still waiting somewhere, or delivered.
        self.assertEqual(
            _rider_count(mediator) + (mediator.deliveries - delivered), riders
        )
        self.assertTrue(_queue_state_is_canonical(mediator))

    def test_stale_sibling_on_a_surviving_line_is_reconciled(self) -> None:
        mediator = _reach_stale_window()
        stale_path = mediator.paths[0]
        (stale,) = _stale_bound_metros(mediator)
        # A second line to remove while the first line's Metro is stale.
        mediator.unlocked_num_paths = max(mediator.unlocked_num_paths, 2)
        mediator.purchased_num_paths = max(mediator.purchased_num_paths, 2)
        self.assertTrue(
            mediator.apply_action({"type": "create_path", "stations": [0, 2]})
        )
        self.assertEqual(len(mediator.paths), 2)
        other = mediator.paths[1]

        self.assertTrue(mediator.remove_path_by_index(1))

        self.assertNotIn(other, mediator.paths)
        self.assertIn(stale_path, mediator.paths)
        self.assertTrue(
            service_cache_is_canonical(mediator, stale, allow_unbound=False)
        )
        self.assertTrue(_queue_state_is_canonical(mediator))

    def test_programmatic_remove_reports_success_only_when_removed(self) -> None:
        env = MiniMetroEnv(reward_mode="deliveries")
        env.mediator = _reach_stale_window()
        _, _, _, info = env.step({"type": "remove_path", "path_index": 0}, dt_ms=0)
        self.assertTrue(info["action_ok"])
        self.assertEqual(env.mediator.paths, [])


class TestRefusedRemovalIsReported(unittest.TestCase):
    def _refusing_env(self) -> MiniMetroEnv:
        env = MiniMetroEnv(reward_mode="deliveries")
        env.reset(seed=3)
        _, _, _, info = env.step({"type": "create_path", "stations": [0, 1]})
        self.assertTrue(info["action_ok"])
        # A genuinely malformed fleet: a Metro owned by the line but missing
        # from the global fleet. Removal must refuse it, and say so.
        env.mediator.assign_locomotive(env.mediator.paths[0])
        env.mediator.metros.clear()
        self.assertFalse(
            _queue_state_is_canonical(env.mediator, allow_stale_bound=True)
        )
        return env

    def test_selectors_return_false_when_the_line_is_kept(self) -> None:
        env = self._refusing_env()
        path = env.mediator.paths[0]
        self.assertFalse(env.mediator.remove_path_by_index(0))
        self.assertFalse(env.mediator.remove_path_by_id(path.id))
        self.assertIn(path, env.mediator.paths)

    def test_refused_programmatic_remove_is_rejected_with_a_reason(self) -> None:
        env = self._refusing_env()
        _, _, _, info = env.step({"type": "remove_path", "path_index": 0})
        self.assertFalse(info["action_ok"])
        self.assertIn("remove_path", info["rejection"])
        self.assertEqual(len(env.mediator.paths), 1)


if __name__ == "__main__":
    unittest.main()
