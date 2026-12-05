"""``Path.move_metro`` moves a Metro the same whether the stop answer is eager or lazy.

The tick passes the costly station-service query as a callable that
``move_metro`` asks only when the answer is read. These tests play real games
and, on every tick, run ``move_metro`` from the same saved state with the
answer computed up front (the old behaviour) and with the lazy callable, and
require identical Metro state.
"""

import os
import sys
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from entity.path import Path
from env import MiniMetroEnv
from harness.game import TurnClock, advance_turn
from tests.game.scripted_line_driver import connect_neighbours

_FIELDS = (
    "speed",
    "current_station",
    "current_segment_idx",
    "current_segment",
    "is_forward",
    "just_arrived_and_stopped",
)


def _state(metro):
    values = {name: getattr(metro, name) for name in _FIELDS}
    values["position"] = metro.position.to_tuple()
    values["degrees"] = getattr(metro.shape, "degrees", None)
    return values


def _restore(metro, saved, position):
    for name in _FIELDS:
        setattr(metro, name, saved[name])
    metro.position = position
    if saved["degrees"] is not None:
        metro.shape.degrees = saved["degrees"]


class LazyStopQuestionTest(unittest.TestCase):
    def _play(self, preset, seed, minutes):
        move = Path.move_metro
        counts = {"asked": 0, "skipped": 0}

        def checked(path, metro, dt_ms, should_stop_at_next_station=False):
            if not callable(should_stop_at_next_station):
                return move(path, metro, dt_ms, should_stop_at_next_station)
            saved, position = _state(metro), metro.position
            move(path, metro, dt_ms, should_stop_at_next_station())
            eager = _state(metro)
            _restore(metro, saved, position)
            asked = []

            def query():
                asked.append(True)
                return should_stop_at_next_station()

            move(path, metro, dt_ms, query)
            counts["asked" if asked else "skipped"] += 1
            self.assertEqual(
                _state(metro),
                eager,
                f"the lazy stop question moved a Metro differently from the "
                f"eager answer, starting at {position} with speed {saved['speed']}",
            )

        env = MiniMetroEnv(rules_preset=preset)
        env.reset(seed=seed)
        clock = TurnClock()
        with mock.patch.object(Path, "move_metro", checked):
            while (
                not env.mediator.is_game_over
                and env.mediator.time_ms < minutes * 60_000
            ):
                connect_neighbours(env)
                advance_turn(env, 5_000, clock)
        return counts

    def test_london_lazy_stop_question_matches_eager(self):
        counts = self._play("mm-current-6", 300, minutes=6)
        self.assertGreater(counts["skipped"], 10_000)
        self.assertGreater(counts["asked"], 100)

    def test_classic_lazy_stop_question_matches_eager(self):
        counts = self._play("mm-current-1", 7, minutes=4)
        self.assertGreater(counts["skipped"], 1_000)
        self.assertGreater(counts["asked"], 100)


if __name__ == "__main__":
    unittest.main()
