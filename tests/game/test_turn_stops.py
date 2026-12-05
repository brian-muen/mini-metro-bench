"""Trains always stop at a line's ends and at sharp turns (mm-current-7).

A stop is forced where the two tracks leave the station in 8-way directions at most
one step (45 degrees) apart, and at every line terminator; elsewhere a train stops
only to serve someone.
"""

import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from env import MiniMetroEnv
from geometry.point import Point
from graph.graph_algo import build_station_nodes_dict
from turn_stops import exit_direction, forced_stop


def station(x, y):
    return SimpleNamespace(position=Point(x, y))


def line(*stations, looped=False):
    return SimpleNamespace(stations=list(stations), is_looped=looped)


class ForcedStopGeometryTest(unittest.TestCase):
    def test_exit_directions_follow_the_first_octilinear_leg(self):
        a = station(0, 0)
        self.assertEqual(exit_direction(a, station(300, 0)), 0)  # east
        self.assertEqual(exit_direction(a, station(0, 300)), 2)  # south (y down)
        self.assertEqual(exit_direction(a, station(-300, -300)), 5)
        # A shallow hop leaves its leftmost station along the horizontal leg.
        self.assertEqual(exit_direction(a, station(300, 100)), 0)

    def test_a_straight_or_right_angled_station_is_not_forced(self):
        a, b = station(0, 0), station(300, 0)
        self.assertFalse(forced_stop(line(a, b, station(600, 0)), b))
        self.assertFalse(forced_stop(line(a, b, station(300, 300)), b))

    def test_a_turn_back_within_45_degrees_is_forced(self):
        a, b = station(0, 0), station(300, 0)
        # Back west-south-west: exits east-to-a (west) and to c (south-west), 1 apart.
        self.assertTrue(forced_stop(line(a, b, station(0, 300)), b))
        # Straight back over itself: the same exit twice.
        self.assertTrue(forced_stop(line(a, b, station(0, 10)), b))

    def test_line_ends_are_always_forced_but_a_loop_has_no_ends(self):
        a, b, c = station(0, 0), station(300, 0), station(300, 300)
        self.assertTrue(forced_stop(line(a, b, c), a))
        self.assertTrue(forced_stop(line(a, b, c), c))
        self.assertFalse(forced_stop(line(a, b, c, looped=True), b))

    def test_a_station_not_on_the_line_is_not_forced(self):
        a, b = station(0, 0), station(300, 0)
        self.assertFalse(forced_stop(line(a, b), station(900, 900)))


class ForcedStopGameTest(unittest.TestCase):
    def make(self, preset):
        env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
        env.reset(seed=0)
        for action in (
            {"type": "create_path", "stations": [0, 1], "loop": False},
            {"type": "assign_locomotive", "path_index": 0},
        ):
            self.assertTrue(env.step(action)[3]["action_ok"], action)
        return env

    def end_answer(self, env):
        mediator = env.mediator
        metro = mediator.paths[0].metros[0]
        self.assertFalse(any(s.passengers for s in mediator.stations))
        self.assertFalse(metro.passengers)
        nodes = build_station_nodes_dict(mediator.stations, mediator.paths)
        return mediator.should_stop_at_next_station(metro, nodes)

    def test_an_empty_train_stops_at_the_line_end_on_mm_current_7(self):
        self.assertTrue(self.end_answer(self.make("mm-current-7")))

    def test_older_presets_still_skip_an_end_with_no_one_to_serve(self):
        self.assertFalse(self.end_answer(self.make("mm-current-6")))


if __name__ == "__main__":
    unittest.main()
