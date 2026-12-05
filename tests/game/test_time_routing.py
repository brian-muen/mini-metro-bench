"""mm-current-12: passengers route by estimated time over specific trains.

Routes include waiting for a specific train, a lap more when it is full or too
soon to catch, and 5 s per change of train. Choose the least time to any station
of the shape, breaking ties in favor of fewer hops.
"""

import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import time_routing
from env import MiniMetroEnv
from harness.records.recorder import RecordingEnv
from harness.records.replay import verify_record
from service_reuse import cached_stop_answer
from time_routing import Timetable, _Connection, first_leg


def station(shape):
    return SimpleNamespace(shape=SimpleNamespace(type=shape))


class _Train:
    def __init__(self, capacity, riders):
        self.capacity, self.passengers = capacity, list(riders)


def train(capacity=6, riders=()):
    return _Train(capacity, riders)


def passenger(shape):
    return SimpleNamespace(destination_shape=SimpleNamespace(type=shape))


def table(lines, laps):
    """``lines``: {train: [(start, end, depart, arrive), ...]} in lap order."""

    built = Timetable.__new__(Timetable)
    built.by_station, built.chain, built.lap = {}, {}, {}
    for metro, hops in lines.items():
        chain = []
        for index, (start, end, depart, arrive) in enumerate(hops):
            connection = _Connection(metro, start, end, depart, arrive, index, index)
            chain.append(connection)
            built.by_station.setdefault(id(start), []).append(connection)
        built.chain[id(metro)] = chain
        built.lap[id(metro)] = (laps[metro], len(chain))
    return built


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.s, self.a, self.b = station("circle"), station("circle"), station("square")
        self.rider = passenger("square")

    def test_the_train_that_gets_there_sooner_wins(self):
        fast, slow = train(), train()
        t = table(
            {fast: [(self.s, self.b, 1.0, 10.0)], slow: [(self.s, self.b, 0.5, 30.0)]},
            {fast: 40.0, slow: 40.0},
        )
        self.assertEqual(first_leg(t, self.rider, self.s), (fast, self.b))

    def test_a_full_train_costs_a_lap_of_waiting(self):
        full, other = train(capacity=1, riders=[passenger("triangle")]), train()
        t = table(
            {full: [(self.s, self.b, 1.0, 10.0)], other: [(self.s, self.b, 1.0, 25.0)]},
            {full: 60.0, other: 60.0},
        )
        self.assertEqual(first_leg(t, self.rider, self.s), (other, self.b))

    def test_a_train_too_soon_to_catch_costs_a_lap(self):
        soon, later = train(), train()
        # Leaving in 0.1 s three stops into its lap needs 0.6 s of slack.
        t = table(
            {
                soon: [(self.a, self.a, 0, 0)] * 3 + [(self.s, self.b, 0.1, 5.0)],
                later: [(self.s, self.b, 2.0, 30.0)],
            },
            {soon: 100.0, later: 100.0},
        )
        self.assertEqual(first_leg(t, self.rider, self.s), (later, self.b))

    def test_a_change_of_train_costs_five_seconds(self):
        direct, first, second = train(), train(), train()
        t = table(
            {
                direct: [(self.s, self.b, 1.0, 20.0)],
                first: [(self.s, self.a, 1.0, 8.0)],
                second: [(self.a, self.b, 9.0, 17.0)],
            },
            {direct: 50.0, first: 50.0, second: 50.0},
        )
        # Via a: arrives at 17 + 5 for the change = 22 > 20 direct.
        self.assertEqual(first_leg(t, self.rider, self.s), (direct, self.b))

    def test_equal_times_go_to_fewer_hops(self):
        one, two = train(), train()
        t = table(
            {
                one: [(self.s, self.b, 1.0, 12.0)],
                two: [(self.s, self.a, 1.0, 6.0), (self.a, self.b, 6.0, 12.0)],
            },
            {one: 50.0, two: 50.0},
        )
        self.assertEqual(first_leg(t, self.rider, self.s), (one, self.b))

    def test_a_rider_stays_on_while_its_train_is_fastest_and_leaves_otherwise(self):
        mine, better = train(), train()
        rider = passenger("square")
        mine.passengers.append(rider)
        t = table(
            {
                mine: [(self.s, self.a, 0.0, 5.0), (self.a, self.b, 8.5, 40.0)],
                better: [(self.s, self.b, 1.0, 10.0)],
            },
            {mine: 80.0, better: 80.0},
        )
        self.assertEqual(first_leg(t, rider, self.s, riding=mine), (better, self.b))
        t = table(
            {mine: [(self.s, self.b, 0.0, 9.0)], better: [(self.s, self.b, 1.0, 10.0)]},
            {mine: 80.0, better: 80.0},
        )
        self.assertEqual(first_leg(t, rider, self.s, riding=mine), (mine, self.b))


class ReviewRegressionTest(unittest.TestCase):
    def test_staying_on_pays_for_the_stops_on_the_way(self):
        s, a, b = station("circle"), station("triangle"), station("square")
        direct, via = train(), train()
        # Direct arrives at 12; via a it arrives at 13.5 (a 3.5 s stop at a).
        t = table(
            {direct: [(s, b, 1.0, 12.0)], via: [(s, a, 0.0, 5.0), (a, b, 8.5, 13.5)]},
            {direct: 50.0, via: 50.0},
        )
        self.assertEqual(first_leg(t, passenger("square"), s), (direct, b))

    def test_a_lap_does_not_count_the_approach_to_the_first_station(self):
        env = MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16)
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        for _ in range(200):
            env.step()
        metro = env.mediator.paths[0].metros[0]
        table_now = time_routing.timetable(env.mediator)
        chain = table_now.chain[id(metro)]
        lap, _ = table_now.lap[id(metro)]
        rides = sum(c.arrive - c.depart for c in chain)
        self.assertAlmostEqual(
            lap, rides + time_routing.STATION_LOADING_COST * len(chain)
        )

    def test_the_timetable_follows_trains_that_moved_this_tick(self):
        env = MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16)
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        mediator = env.mediator
        before = time_routing.timetable(mediator)
        metro = mediator.paths[0].metros[0]
        metro.position = metro.current_segment.point_at_progress(0.5)
        self.assertIsNot(time_routing.timetable(mediator), before)


class RiderPlanTest(unittest.TestCase):
    """A rider's stored plan names its own train's line, as reroutes and line removal
    expect (a stale plan made every replace_path of that line fail its consistency
    check)."""

    def test_every_rider_plans_to_get_off_its_own_line(self):
        env = MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16)
        env.reset(seed=0)
        mediator = env.mediator
        mediator.stations = list(mediator.all_stations)[:6]
        mediator.tunnel_bonus = 10
        for stations in ([0, 1, 2], [3, 1, 4], [5, 2, 0]):
            env.step({"type": "create_path", "stations": stations, "loop": False})
        for index in (0, 1, 2):
            env.step({"type": "assign_locomotive", "path_index": index})
        checked = 0
        for _ in range(4000):
            env.step()
            for path in mediator.paths:
                for metro in path.metros:
                    for rider in metro.passengers:
                        plan = mediator.travel_plans.get(rider)
                        self.assertIsNotNone(plan)
                        self.assertIs(plan.next_path, path)
                        self.assertTrue(
                            any(s is plan.next_station for s in path.stations)
                        )
                        checked += 1
        self.assertGreater(checked, 100)

    def test_a_line_carrying_riders_can_be_rerouted(self):
        env = MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16)
        env.reset(seed=0)
        mediator = env.mediator
        mediator.stations = list(mediator.all_stations)[:6]
        mediator.tunnel_bonus = 10
        for stations in ([0, 1, 2], [3, 1, 4], [5, 2, 0]):
            env.step({"type": "create_path", "stations": stations, "loop": False})
        for index in (0, 1, 2):
            env.step({"type": "assign_locomotive", "path_index": index})
        refused = []
        for tick in range(4000):
            env.step()
            if tick % 200 == 199:
                path = mediator.paths[0]
                stops = [mediator.stations.index(s) for s in path.stations]
                info = env.step(
                    {
                        "type": "replace_path",
                        "path_index": 0,
                        "stations": stops,
                        "loop": True,
                    }
                )[3]
                if not info["action_ok"]:
                    refused.append(info.get("rejection"))
                env.step(
                    {
                        "type": "replace_path",
                        "path_index": 0,
                        "stations": stops,
                        "loop": False,
                    }
                )
        consistency = [r for r in refused if "internal consistency" in (r or "")]
        self.assertEqual(consistency, [])


class PresetTest(unittest.TestCase):
    def play(self, preset, ticks=4000):
        env = MiniMetroEnv(rules_preset=preset, dt_ms=16)
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        env.step({"type": "assign_locomotive", "path_index": 0})
        for _ in range(ticks):
            env.step()
        return env.mediator

    def test_a_game_delivers_and_skips_the_stop_caches(self):
        mediator = self.play("mm-current-12")
        self.assertGreater(mediator.deliveries, 0)
        metro = mediator.paths[0].metros[0]
        nodes = {}
        self.assertIsNone(
            cached_stop_answer(mediator, metro, mediator.stations[0], nodes)[2]
        )

    def test_a_recorded_game_replays(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-12"))
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        for _ in range(1500):
            env.step()
        result = verify_record(env.record())
        self.assertTrue(result.ok, result.describe())

    def test_every_boarder_takes_its_fastest_train(self):
        env = MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16)
        env.reset(seed=0)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        env.step({"type": "assign_locomotive", "path_index": 0})
        mediator, checked = env.mediator, 0
        for _ in range(3000):
            env.step()
            for metro in mediator.paths[0].metros:
                here = metro.current_station
                if here is None:
                    continue
                for boarder in time_routing.boarders(mediator, metro, here, False):
                    leg = first_leg(time_routing.timetable(mediator), boarder, here)
                    self.assertIs(leg[0], metro)
                    checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
