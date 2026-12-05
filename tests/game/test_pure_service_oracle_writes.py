"""The pure station-service oracle leaves the whole game as it found it.

``pure_service_action`` saves and restores only the state its oracle can write
(the plan mapping, the plans of riders aboard the Metro or waiting at the
station, those passenger lists, and both seeded RNGs). These tests play real
games and fingerprint every plan, every passenger list and both RNGs around
each call, so an oracle change that writes anything else fails here instead of
silently changing later ticks.
"""

import os
import sys
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import fleet_validation
import passenger_capacity
import passenger_flow
from env import MiniMetroEnv
from graph.graph_algo import build_station_nodes_dict
from harness.game import TurnClock, advance_turn
from tests.game.scripted_line_driver import churn_lines, connect_neighbours


def _value(value):
    return value if value is None or type(value) in (int, bool) else id(value)


def _fingerprint(host):
    plans = []
    for passenger, plan in host.travel_plans.items():
        fields = tuple(sorted((k, _value(v)) for k, v in vars(plan).items()))
        nodes = tuple(id(node) for node in plan.node_path)
        plans.append((id(passenger), id(plan), fields, nodes))
    holders = tuple(
        (id(holder), tuple(id(p) for p in holder.passengers))
        for holder in (host, *host.stations, *host.metros)
    )
    return (
        tuple(plans),
        holders,
        host.context.python_random.getstate(),
        repr(host.context.numpy_random.bit_generator.state),
    )


def _play(test, preset, seed, minutes, churn=False):
    calls = {"n": 0}
    original = passenger_capacity.pure_service_action

    def checked(host, metro, station, nodes):
        before = _fingerprint(host)
        result = original(host, metro, station, nodes)
        calls["n"] += 1
        test.assertEqual(
            _fingerprint(host),
            before,
            f"pure_service_action wrote game state on call {calls['n']} at "
            f"{host.time_ms} ms; widen its snapshot to cover what it wrote",
        )
        return result

    env = MiniMetroEnv(rules_preset=preset)
    env.reset(seed=seed)
    clock = TurnClock()
    turn = 0
    with (
        mock.patch.object(passenger_capacity, "pure_service_action", checked),
        mock.patch.object(passenger_flow, "pure_service_action", checked),
        mock.patch.object(fleet_validation, "pure_service_action", checked),
    ):
        while not env.mediator.is_game_over and env.mediator.time_ms < minutes * 60_000:
            connect_neighbours(env)
            if churn:
                churn_lines(env, turn)
            advance_turn(env, 5_000, clock)
            turn += 1
    return env, calls["n"]


class PureServiceOracleWritesTest(unittest.TestCase):
    def test_london_training_game_oracle_restores_everything(self):
        env, calls = _play(self, "mm-current-6", 300, minutes=4)
        self.assertGreater(calls, 500)
        self.assertGreater(len(env.mediator.paths), 1)
        self.assertGreater(env.mediator.deliveries, 0)

    def test_stale_next_station_aboard_is_restored(self):
        # The oracle's unload checks call TravelPlan.get_next_station, which
        # rewrites next_station; a rider whose plan holds None must keep None.
        env, _ = _play(self, "mm-current-6", 300, minutes=4)
        mediator = env.mediator
        riders = [
            (metro, rider, mediator.travel_plans[rider])
            for metro in mediator.metros
            for rider in metro.passengers
            if rider in mediator.travel_plans
            and mediator.travel_plans[rider].node_path
            and metro.current_segment is not None
        ]
        self.assertTrue(riders, "the scripted game should leave riders aboard")
        nodes = build_station_nodes_dict(mediator.stations, mediator.paths)
        for metro, _, plan in riders:
            plan.next_station = None
        for metro, _, plan in riders:
            station = mediator.get_next_station_for_metro(metro)
            passenger_capacity.pure_service_action(mediator, metro, station, nodes)
            self.assertIsNone(plan.next_station)

    def test_line_churn_game_oracle_restores_everything(self):
        env, calls = _play(self, "mm-current-1", 7, minutes=5, churn=True)
        # A repeated stop question reuses its answer, so this counts distinct
        # oracle runs. Each one is fingerprinted above.
        self.assertGreater(calls, 100)
        self.assertGreater(env.mediator.deliveries, 0)

    def test_classic_game_oracle_restores_everything(self):
        env, calls = _play(self, "mm-current-1", 7, minutes=4)
        # A repeated stop question reuses its answer, so this counts distinct
        # oracle runs. Each one is fingerprinted above.
        self.assertGreater(calls, 100)
        self.assertGreater(env.mediator.deliveries, 0)


if __name__ == "__main__":
    unittest.main()
