"""mm-current-11: trains slow where another line crosses, and the forced Tunnel offer.

Trains are capped at 0.4 of top speed within 30 game units of a crossing.
A Tunnel offer is forced in before the weighted draw when tunnels run low.
"""

import os
import random
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import crossing_slowdown
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from harness.records.replay import verify_record
from offers import OfferKind, generate_offers
from weekly_offers import forced_tunnel_chance

LINES = ([0, 1, 2], [3, 0, 4, 5], [6, 1, 7, 8])


def _network(preset):
    env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
    env.reset(seed=0)
    mediator = env.mediator
    mediator.stations = list(mediator.all_stations)[:9]
    mediator.tunnel_bonus = 10
    for stations in LINES:
        assert env.step({"type": "create_path", "stations": stations, "loop": False})[
            3
        ]["action_ok"]
    for index in range(len(LINES)):
        env.step({"type": "assign_locomotive", "path_index": index})
    return env


def _speeds_on_crossings(env, ticks=4000):
    """(speed / top speed) for every tick a train is inside a crossing window."""

    table = crossing_slowdown._crossings(env.mediator)
    seen = []
    for _ in range(ticks):
        env.step()
        for path in env.mediator.paths:
            for metro in path.metros:
                marks = table.get(id(metro.current_segment))
                if not marks:
                    continue
                points = crossing_slowdown._points(metro.current_segment)
                total = sum(
                    ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                    for a, b in zip(points, points[1:])
                )
                here = metro.current_segment.progress_of(metro.position) * total
                if any(abs(here - m) < crossing_slowdown.WINDOW - 2 for m in marks):
                    seen.append(metro.speed / metro.max_speed)
    return seen


class CrossingSlowdownTest(unittest.TestCase):
    def test_trains_cross_other_lines_at_most_four_tenths_speed(self):
        seen = _speeds_on_crossings(_network("mm-current-11"))
        self.assertGreater(len(seen), 20, "no train passed a line crossing")
        self.assertLessEqual(max(seen), crossing_slowdown.SLOW + 1e-9)

    def test_mm_current_10_crosses_at_full_speed(self):
        seen = _speeds_on_crossings(_network("mm-current-10"))
        self.assertGreater(max(seen), crossing_slowdown.SLOW + 0.1)

    def test_a_game_with_crossings_replays(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-11"))
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
        env.step({"type": "create_path", "stations": [2, 0], "loop": False})
        env.step({"type": "assign_locomotive", "path_index": 0})
        env.step({"type": "assign_locomotive", "path_index": 1})
        for _ in range(500):
            env.step()
        result = verify_record(env.record())
        self.assertTrue(result.ok, result.describe())


class CrossingPointsTest(unittest.TestCase):
    def test_a_crossing_on_an_arc_vertex_is_found(self):
        from original_bend import original_lane_polyline

        lane = original_lane_polyline((0.0, 0.0), (200.0, 100.0), 0.0, (100.0, 0.0))
        x, y = lane[2]  # an interior arc vertex, away from both stations
        marks = crossing_slowdown._crossing_distances(
            lane, [((x, y - 50), (x, y + 50))]
        )
        self.assertEqual(len(marks), 1)

    def test_touching_at_a_station_is_not_a_crossing(self):
        lane = ((0.0, 0.0), (100.0, 0.0))
        self.assertEqual(
            crossing_slowdown._crossing_distances(lane, [((0.0, 0.0), (0.0, 50.0))]), []
        )

    def test_a_train_on_a_removed_line_is_not_slowed(self):
        env = _network("mm-current-11")
        for _ in range(400):
            env.step()
        held = [
            m for p in env.mediator.paths for m in p.metros if m.current_station is None
        ]
        self.assertTrue(held)
        for metro in held:
            metro.speed_cap = crossing_slowdown.SLOW * metro.max_speed
        index = next(
            i
            for i, p in enumerate(env.mediator.paths)
            if any(m is held[0] for m in p.metros)
        )
        self.assertTrue(
            env.step({"type": "remove_path", "path_index": index})[3]["action_ok"]
        )
        env.step()
        self.assertIsNone(held[0].speed_cap)


class ForcedTunnelOfferTest(unittest.TestCase):
    WEIGHTS = (("new_line", 1.0), ("tunnel", 0.4), ("carriage", 1.0))

    def draw(self, chance, seed=1):
        return generate_offers(
            random.Random(seed),
            count=2,
            tunnels_bounded=True,
            locomotive_offered=False,
            weights=self.WEIGHTS,
            forced_tunnel_chance=chance,
        )

    def test_a_forced_tunnel_comes_first_and_the_other_offer_is_not_a_tunnel(self):
        offers = self.draw(1.0)
        self.assertEqual(offers[0].kind, OfferKind.TUNNEL)
        self.assertNotEqual(offers[1].kind, OfferKind.TUNNEL)
        self.assertEqual(len(offers), 2)

    def test_tunnels_are_offered_more_often_when_they_run_out(self):
        def tunnel_weeks(chance):
            return sum(
                any(o.kind is OfferKind.TUNNEL for o in self.draw(chance, seed))
                for seed in range(400)
            )

        self.assertGreater(tunnel_weeks(0.7), tunnel_weeks(0.0) + 60)

    def test_the_chance_follows_the_tunnels_left(self):
        def chance(left, forced=True):
            ruleset = SimpleNamespace(forced_tunnel_offer=forced)
            return forced_tunnel_chance(
                SimpleNamespace(ruleset=ruleset, available_tunnels=left)
            )

        self.assertEqual(
            [chance(0), chance(1), chance(2), chance(5)], [0.7, 0.4, 0.0, 0.0]
        )
        self.assertIsNone(chance(0, forced=False))


if __name__ == "__main__":
    unittest.main()
