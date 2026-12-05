"""A quiet London tick matches the Python tick and actually takes the fast path.

The fast path coasts, dwells, and ages. A train that must brake or arrive uses
the Python move for that train. The digest is the recorded game, so a
divergence here is a wrong tick.
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import accel
from env import MiniMetroEnv
from harness.game import TurnClock, advance_turn
from state_digest import canonical_state_document
from tests.game.scripted_line_driver import connect_neighbours

_KERNEL = accel.load("tick")


def _play(quiet_tick):
    if _KERNEL is None:
        raise unittest.SkipTest("tick kernel not built")
    previous = _KERNEL.quiet_tick
    _KERNEL.quiet_tick = quiet_tick
    try:
        env = MiniMetroEnv(rules_preset="mm-current-6")
        env.reset(seed=300)
        clock = TurnClock()
        for _turn in range(4):
            connect_neighbours(env)
            if env.mediator.is_game_over:
                break
            advance_turn(env, 5_000, clock)
        return canonical_state_document(env.mediator)
    finally:
        _KERNEL.quiet_tick = previous


class QuietTickTest(unittest.TestCase):
    def test_a_quiet_london_stretch_matches_the_python_tick(self):
        hits = []
        real = _KERNEL.quiet_tick if _KERNEL is not None else None

        def counting(host, dt_ms, get_graph_builder):
            result = real(host, dt_ms, get_graph_builder)
            if result:
                hits.append(dt_ms)
            return result

        plain = _play(lambda *_args, **_kwargs: None)
        fast = _play(counting)
        self.assertEqual(fast, plain)
        self.assertGreater(
            len(hits),
            100,
            "the quiet tick never ran, so this does not test it",
        )

    def test_a_quiet_tick_measures_each_coast_once(self):
        if _KERNEL is None:
            self.skipTest("tick kernel not built")
        lane = accel.load("lane")
        if lane is None:
            self.skipTest("lane kernel not built")
        measured = []
        committed = []
        real_prepare = lane.coast_prepared
        real_commit = lane.commit_coast

        def prepare(*args, **kwargs):
            result = real_prepare(*args, **kwargs)
            if kwargs.get("dry") and type(result) is tuple and len(result) == 3:
                measured.append(result)
            return result

        def commit(*args, **kwargs):
            committed.append(args)
            return real_commit(*args, **kwargs)

        repeated = []
        real_tick = _KERNEL.quiet_tick

        def counting(host, dt_ms, get_graph_builder):
            measured_before = len(measured)
            committed_before = len(committed)
            result = real_tick(host, dt_ms, get_graph_builder)
            if result:
                fresh = len(measured) - measured_before
                wrote = len(committed) - committed_before
                if fresh != wrote:
                    repeated.append((fresh, wrote))
            return result

        lane.coast_prepared = prepare
        lane.commit_coast = commit
        try:
            plain = _play(lambda *_args, **_kwargs: None)
            fast = _play(counting)
        finally:
            lane.coast_prepared = real_prepare
            lane.commit_coast = real_commit
        self.assertEqual(fast, plain)
        self.assertGreater(len(committed), 0, "no coast was committed")
        self.assertEqual(
            repeated,
            [],
            "a quiet tick measured a coast a different number of times than it wrote it",
        )

    def test_a_braking_train_skips_the_passenger_step(self):
        from mediator import Mediator

        if _KERNEL is None:
            self.skipTest("tick kernel not built")
        calls = []
        real = Mediator.move_passengers

        def counting(host, dt_ms):
            calls.append(dt_ms)
            return real(host, dt_ms)

        Mediator.move_passengers = counting
        try:
            _play(lambda *_args, **_kwargs: None)
            python_calls = len(calls)
            calls.clear()
            fast = _play(_KERNEL.quiet_tick)
            fast_calls = len(calls)
            plain = _play(lambda *_args, **_kwargs: None)
        finally:
            Mediator.move_passengers = real
        self.assertEqual(fast, plain)
        self.assertGreater(python_calls, 0, "the python tick never moved passengers")
        self.assertLess(
            fast_calls,
            python_calls,
            "a braking train still ran the passenger step for the whole tick",
        )

    def test_a_quiet_tick_ages_without_the_python_waiting_pass(self):
        import passenger_flow

        if _KERNEL is None:
            self.skipTest("tick kernel not built")
        calls = []
        real = passenger_flow.update_waiting_and_game_over

        def counting(host, dt_ms):
            calls.append(dt_ms)
            return real(host, dt_ms)

        hits = []
        real_tick = _KERNEL.quiet_tick

        def counting_tick(host, dt_ms, get_graph_builder):
            result = real_tick(host, dt_ms, get_graph_builder)
            if result:
                hits.append(dt_ms)
            return result

        passenger_flow.update_waiting_and_game_over = counting
        try:
            _play(lambda *_args, **_kwargs: None)
            calls.clear()
            fast = _play(counting_tick)
            aged_in_python = len(calls)
            hits_during_fast = len(hits)
            plain = _play(lambda *_args, **_kwargs: None)
        finally:
            passenger_flow.update_waiting_and_game_over = real
        self.assertEqual(fast, plain)
        self.assertGreater(
            hits_during_fast,
            100,
            "the quiet tick never ran, so this does not test aging",
        )
        self.assertLess(
            aged_in_python,
            hits_during_fast,
            "a quiet tick still aged passengers through the Python pass",
        )

    def test_compiled_aging_matches_the_waiting_rule(self):
        from game_over_update import update_waiting_and_game_over

        if _KERNEL is None:
            self.skipTest("tick kernel not built")
        _KERNEL._modules()

        class Passenger:
            def __init__(self, wait):
                self.wait_ms = wait

        class Station:
            def __init__(self, waits, timer, interchange=False):
                self.passengers = [Passenger(wait) for wait in waits]
                self.overcrowding_ms = timer
                self.is_interchange = interchange

        def make(rule, stations, suppressed=False, over=False):
            box = type("Host", (), {})()
            box.is_game_over = over
            box.passenger_max_wait_time_ms = 1000
            box.game_over_rule = rule
            box.stations = stations
            box.game_over_suppressed = suppressed
            box.station_overcrowding_limit_ms = 50
            box.station_overcrowding_threshold = 6
            box.overdue_passenger_threshold = 2
            box.overcrowded_station = None
            return box

        def copy_stations(stations):
            return [
                Station(
                    [passenger.wait_ms for passenger in station.passengers],
                    station.overcrowding_ms,
                    station.is_interchange,
                )
                for station in stations
            ]

        def picture(box):
            ended = None
            if box.overcrowded_station is not None:
                ended = box.stations.index(box.overcrowded_station)
            return (
                box.is_game_over,
                ended,
                [
                    (station.overcrowding_ms, [p.wait_ms for p in station.passengers])
                    for station in box.stations
                ],
            )

        def pair(stations, rule="overcrowding", suppressed=False, over=False, dt=20):
            left = make(rule, stations, suppressed, over)
            right = make(rule, copy_stations(stations), suppressed, over)
            update_waiting_and_game_over(left, dt)
            applied = _KERNEL.age_waiting(right, dt)
            self.assertIs(applied, True)
            self.assertEqual(picture(left), picture(right))

        pair([Station([10] * 10, 30), Station([10] * 10, 30, interchange=True)])
        pair([Station([], 5)])
        pair([Station([0] * 7, 40), Station([0] * 7, 40)])
        pair([Station([0] * 7, 40), Station([0] * 7, 40)], suppressed=True)
        pair([Station([900, 950, 1000], 4)], rule="overdue_passengers", dt=100)
        pair([Station([3], 7)], over=True)

        odd = Station([1.5], 4)
        odd_host = make("overcrowding", [odd])
        self.assertIsNone(_KERNEL.age_waiting(odd_host, 20))
        self.assertEqual(odd.passengers[0].wait_ms, 1.5)
        self.assertFalse(odd_host.is_game_over)

        unknown = Station([1], 4)
        unknown_host = make("other", [unknown])
        self.assertIsNone(_KERNEL.age_waiting(unknown_host, 20))
        self.assertEqual(unknown.passengers[0].wait_ms, 1)
        self.assertEqual(unknown.overcrowding_ms, 4)


if __name__ == "__main__":
    unittest.main()
