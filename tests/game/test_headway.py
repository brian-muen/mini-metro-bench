"""A train waits at a station while the train ahead is too close (mm-current-7).

On a line with two or more trains, a train standing at the end of a link holds
while the track distance to the
next train ahead (following reversals) is under 0.8 x line length / train count.
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from env import MiniMetroEnv
from headway import gap_ahead, track_length


class HeadwayTest(unittest.TestCase):
    def make(self, preset):
        env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
        env.reset(seed=0)
        for action in (
            {"type": "create_path", "stations": [0, 1, 2], "loop": False},
            {"type": "assign_locomotive", "path_index": 0},
            {"type": "assign_locomotive", "path_index": 0},
        ):
            self.assertTrue(env.step(action)[3]["action_ok"], action)
        return env

    def departures(self, env, steps=4000):
        """Gaps ahead of the second train each time it leaves a station."""

        path = env.mediator.paths[0]
        second = path.metros[1]
        gaps, resting = [], False
        for _ in range(steps):
            env.step()
            if resting and second.speed > 0:
                gaps.append(gap_ahead(path, second))
            resting = second.speed == 0
        return gaps, 0.8 * track_length(path) / 2

    def test_a_train_leaves_a_station_only_once_the_one_ahead_is_far_enough(self):
        gaps, needed = self.departures(self.make("mm-current-7"))
        self.assertTrue(gaps)
        # One tick of travel at most separates the hold from the departure.
        self.assertTrue(all(gap >= needed - 5 for gap in gaps), (gaps, needed))

    def test_older_presets_let_trains_bunch_up(self):
        gaps, needed = self.departures(self.make("mm-current-6"))
        self.assertTrue(any(gap < needed / 2 for gap in gaps), (gaps, needed))


if __name__ == "__main__":
    unittest.main()
