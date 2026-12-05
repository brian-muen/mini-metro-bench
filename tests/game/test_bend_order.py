"""mm-current-10: rank the two possible bend orders for each hop.

The two shapes of a hop are ranked by tunnel, crossings of other lines, then the start
station's direction (north for a new stop; straight on for a short continuing hop).
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from bend_order import SHORT_HOP, candidates, choose, direction, exit_direction
from crossings import routed_corners
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from harness.records.replay import verify_record
from save_game import save_game


def first_leg(start, end, corner):
    return exit_direction(start, end, corner)


class RankingTest(unittest.TestCase):
    def test_the_live_game_drew_this_hop_diagonal_first(self):
        # A hop ~390 px right and ~245 px up should leave diagonally north-east.
        start, end = (0.0, 0.0), (390.0, -245.0)
        self.assertEqual(first_leg(start, end, choose(start, end)), 1)  # north-east

    def test_a_new_stop_leaves_along_the_shape_nearest_north(self):
        start = (0.0, 0.0)
        # East-south-east: east (2 from north) beats south-east (3).
        self.assertEqual(
            first_leg(start, (300.0, 100.0), choose(start, (300.0, 100.0))), 2
        )
        # South-south-west: south-west (3) beats south (4).
        end = (-100.0, 300.0)
        self.assertEqual(first_leg(start, end, choose(start, end)), 5)

    def test_the_order_follows_the_line_not_the_leftmost_station(self):
        a, b = (0.0, 0.0), (300.0, 100.0)
        self.assertNotEqual(choose(a, b), choose(b, a))

    def test_a_dry_shape_beats_a_tunnel_whatever_its_direction(self):
        start, end = (0.0, 0.0), (300.0, 100.0)
        north_first = choose(start, end)

        def wet(legs):
            return tuple(legs[1]) == tuple(north_first)

        corner = choose(start, end, in_water=wet)
        self.assertNotEqual(corner, north_first)

    def test_fewer_line_crossings_beat_direction(self):
        start, end = (0.0, 0.0), (300.0, 100.0)
        north_first = choose(start, end)
        # A line cutting only the north-first shape's first leg.
        blocker = ((100.0, -50.0), (100.0, 50.0))
        self.assertNotEqual(choose(start, end, others=[blocker]), north_first)

    def test_a_short_continuing_hop_carries_straight_on(self):
        start, end = (0.0, 0.0), (40.0, 12.0)
        self.assertLess(((end[0]) ** 2 + end[1] ** 2) ** 0.5, SHORT_HOP)
        # Arriving heading south-east, it leaves south-east rather than east.
        corner = choose(start, end, previous_leg=3)
        self.assertEqual(first_leg(start, end, corner), 3)
        self.assertEqual(first_leg(start, end, choose(start, end)), 2)

    def test_lined_up_stations_have_no_bend(self):
        self.assertEqual(candidates((0.0, 0.0), (100.0, 100.0)), [])
        self.assertIsNone(choose((0.0, 0.0), (0.0, 50.0)))
        self.assertEqual(direction((0.0, -1.0)), 0)


class PresetTest(unittest.TestCase):
    def make(self):
        env = MiniMetroEnv(rules_preset="mm-current-10", dt_ms=16)
        env.reset(seed=0)
        return env

    def test_a_line_drives_its_configured_corners(self):
        env = self.make()
        assert env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})[
            3
        ]["action_ok"]
        path = env.mediator.paths[0]
        corners = routed_corners(path)
        self.assertEqual(len(corners), 2)
        for segment, corner in zip(path.path_segments, corners):
            start = segment.start_station.position.to_tuple()
            end = segment.end_station.position.to_tuple()
            if corner is not None:
                self.assertIn(
                    first_leg(start, end, corner),
                    [first for first, _ in candidates(start, end)],
                )

    def test_a_hop_keeps_its_shape_when_another_line_is_built(self):
        env = self.make()
        env.step({"type": "create_path", "stations": [0, 1], "loop": False})
        before = routed_corners(env.mediator.paths[0])
        env.step({"type": "create_path", "stations": [1, 2], "loop": False})
        self.assertEqual(routed_corners(env.mediator.paths[0]), before)

    def test_a_reroute_keeps_the_shapes_of_the_hops_it_keeps(self):
        env = self.make()
        assert env.step({"type": "create_path", "stations": [0, 1], "loop": False})[3][
            "action_ok"
        ]
        path = env.mediator.paths[0]
        replaced = {"type": "replace_path", "path_index": 0, "loop": False}
        assert env.step({**replaced, "stations": [0, 2, 1]})[3]["action_ok"]
        kept = path.hop_corners
        self.assertEqual(
            set(kept),
            {
                (id(path.stations[0]), id(path.stations[1])),
                (id(path.stations[1]), id(path.stations[2])),
            },
        )
        hop = (id(path.stations[1]), id(path.stations[2]))
        assert env.step({**replaced, "stations": [2, 1]})[3]["action_ok"]
        self.assertEqual(path.hop_corners, {hop: kept[hop]})

    def test_the_geometry_needs_its_preset_and_cannot_be_saved(self):
        with self.assertRaisesRegex(ValueError, "rules_preset='mm-current-10'"):
            MiniMetroEnv(line_geometry="original-routed")
        env = self.make()
        env.mediator.line_geometry = "original-routed"
        with self.assertRaisesRegex(ValueError, "original-routed"):
            save_game(env.mediator, "/private/tmp/never-written.json")

    def test_a_recorded_game_replays(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-10"))
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
        env.step({"type": "assign_locomotive", "path_index": 0})
        for _ in range(300):
            env.step()
        result = verify_record(env.record())
        self.assertTrue(result.ok, result.describe())


if __name__ == "__main__":
    unittest.main()
