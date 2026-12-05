"""The oracle's light pre-boarding save agrees with the fully snapshotted oracle.

Running the shipped code, ``pure_service_action`` saves only riders'
``next_station`` fields for the steps before its boarding search and
snapshots the boarding search alone; anything else (a replaced method, an
overridden plan, a fake host) takes the fully snapshotted path. Each test
compares it with a verbatim copy of the old oracle, which snapshotted the
whole query: same action and passenger, same exception, same state after.
"""

import functools
import os
import sys
import unittest
from collections import Counter
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import fleet_validation
import passenger_capacity
import passenger_flow
import service_oracle_guard
from entity.carriage import Carriage
from entity.passenger import Passenger
from env import MiniMetroEnv
from graph.graph_algo import build_station_nodes_dict
from harness.game import TurnClock, advance_turn
from mediator import Mediator
from tests.game.scripted_line_driver import churn_lines, connect_neighbours
from tests.game.test_pure_service_oracle_writes import _fingerprint
from travel_plan import TravelPlan

ORACLE = passenger_capacity.pure_service_action


def _light(host, metro, station):
    """The fields the oracle would save, or None where it snapshots everything."""

    return service_oracle_guard.saved_rider_stations(
        host, metro, station, passenger_capacity.next_service_action
    )


def _old_oracle(host, metro, station, nodes):
    snapshot = passenger_capacity._query_snapshot(host, metro, station)
    try:
        return passenger_capacity.next_service_action(
            host, metro, station, nodes, mutate_travel_plans=False
        )
    finally:
        passenger_capacity._restore_query(host, snapshot)


def _outcome(call, *args):
    """(action kind, passenger id) or (exception type, message), and the state after."""

    try:
        action = call(*args)
        result = action if action is None else (action[0], id(action[1]))
    except Exception as error:  # noqa: BLE001 - the exception is the outcome
        result = (type(error), str(error))
    return result, _fingerprint(args[0])


def _assert_same(test, host, metro, station, nodes):
    before = _fingerprint(host)
    new, new_state = _outcome(ORACLE, host, metro, station, nodes)
    old, old_state = _outcome(_old_oracle, host, metro, station, nodes)
    test.assertEqual(new, old, f"oracle chose {new}, the old oracle {old}")
    test.assertEqual(new_state, before, "the oracle wrote game state")
    test.assertEqual(old_state, before, "the old oracle wrote game state")
    return new


def _play(test, preset, seed, minutes, churn=False):
    outcomes = Counter()
    light = Counter()

    def checked(host, metro, station, nodes):
        light[_light(host, metro, station) is not None] += 1
        result = _assert_same(test, host, metro, station, nodes)
        outcomes[result if result is None else result[0]] += 1
        return ORACLE(host, metro, station, nodes)

    env = MiniMetroEnv(rules_preset=preset)
    env.reset(seed=seed)
    clock = TurnClock()
    turn = 0
    with (
        mock.patch.object(passenger_flow, "pure_service_action", checked),
        mock.patch.object(fleet_validation, "pure_service_action", checked),
    ):
        while not env.mediator.is_game_over and env.mediator.time_ms < minutes * 60_000:
            connect_neighbours(env)
            if churn:
                churn_lines(env, turn)
            advance_turn(env, 5_000, clock)
            turn += 1
    test.assertEqual(light[False], 0, f"a shipped game took the full snapshot: {light}")
    return outcomes


def _one_line_game():
    env = MiniMetroEnv(rules_preset="mm-current-1")
    env.reset(seed=7)
    env.step({"type": "create_path", "stations": [0, 1, 2], "loop": False})
    env.step({"type": "assign_locomotive", "path_index": 0})
    mediator = env.mediator
    metro = mediator.metros[0]
    station = mediator.get_next_station_for_metro(metro)
    nodes = build_station_nodes_dict(mediator.stations, mediator.paths)
    return mediator, metro, station, nodes


def _board(mediator, holder, shape, plan=None):
    rider = Passenger(shape)
    holder.passengers.append(rider)
    mediator.passengers.append(rider)
    if plan is not None:
        mediator.travel_plans[rider] = plan
    return rider


def _other_shape(mediator, station):
    return next(
        s.shape for s in mediator.stations if s.shape.type != station.shape.type
    )


class OracleShortcutTest(unittest.TestCase):
    def _assert_outcomes(self, outcomes, *expected):
        for outcome in expected:
            self.assertGreater(
                outcomes[outcome], 0, f"no {outcome} answers: {outcomes}"
            )

    def test_london_oracle_matches_the_old_oracle(self):
        outcomes = _play(self, "mm-current-6", 300, minutes=5)
        self._assert_outcomes(outcomes, "destination", "transfer", "board", None)

    def test_classic_line_churn_oracle_matches_the_old_oracle(self):
        outcomes = _play(self, "mm-current-1", 7, minutes=5, churn=True)
        self._assert_outcomes(outcomes, "destination", "board", None)

    def test_a_full_train_of_transfers_transfers_only_where_there_is_room(self):
        # Games rarely bring a full train of transfer riders to a full station,
        # so the transfer room check is pinned on a built state instead.
        for station_full in (False, True):
            with self.subTest(station_full=station_full):
                mediator, metro, station, nodes = _one_line_game()
                elsewhere = _other_shape(mediator, station)
                riders = []
                while metro.has_room():
                    riders.append(
                        _board(mediator, metro, elsewhere, TravelPlan([nodes[station]]))
                    )
                while station_full and station.has_room():
                    _board(mediator, station, elsewhere)
                expected = None if station_full else ("transfer", id(riders[0]))
                self.assertEqual(
                    _assert_same(self, mediator, metro, station, nodes), expected
                )

    def test_a_rider_after_a_delivery_with_a_broken_plan_fails_like_the_old_oracle(
        self,
    ):
        # The old oracle reads every rider's plan before choosing the delivery.
        for broken in ("empty", "exhausted"):
            with self.subTest(plan=broken):
                mediator, metro, station, nodes = _one_line_game()
                _board(mediator, metro, station.shape)
                plan = TravelPlan([] if broken == "empty" else [nodes[station]])
                if broken == "exhausted":
                    plan.next_station_idx = 1
                _board(mediator, metro, _other_shape(mediator, station), plan)
                result = _assert_same(self, mediator, metro, station, nodes)
                expected = AttributeError if broken == "empty" else IndexError
                self.assertIs(result[0], expected)

    def _assert_full_snapshot(self, mediator, metro, station, nodes):
        self.assertIsNone(_light(mediator, metro, station))
        return _assert_same(self, mediator, metro, station, nodes)

    def test_replaced_code_takes_the_full_snapshot(self):
        # Each replacement draws from the seeded RNG; only the full snapshot puts
        # the draw back, as the old oracle did.
        def drawing(original):
            def replacement(self, *args):
                self.context.python_random.random()
                return original(self, *args)

            return replacement

        next_station = TravelPlan.get_next_station

        def drawing_plan(plan):
            plan_host[0].context.python_random.random()
            return next_station(plan)

        plan_host = []
        replacements = {
            "mediator unloading": lambda: mock.patch.object(
                Mediator,
                "get_unloading_candidates_for_metro",
                drawing(Mediator.get_unloading_candidates_for_metro),
            ),
            "mediator can-board": lambda: mock.patch.object(
                Mediator,
                "can_board_at_station",
                drawing(Mediator.can_board_at_station),
            ),
            "plan class": lambda: mock.patch.object(
                TravelPlan, "get_next_station", drawing_plan
            ),
            "next_service_action": lambda: mock.patch.object(
                passenger_capacity,
                "next_service_action",
                mock.Mock(wraps=passenger_capacity.next_service_action),
            ),
        }
        for name, replace in replacements.items():
            with self.subTest(replaced=name):
                mediator, metro, station, nodes = _one_line_game()
                plan_host[:] = [mediator]
                _board(
                    mediator,
                    metro,
                    _other_shape(mediator, station),
                    TravelPlan([nodes[station]]),
                )
                with replace():
                    self._assert_full_snapshot(mediator, metro, station, nodes)

    def test_replacements_copying_the_originals_names_take_the_full_snapshot(self):
        def drawing_wrapper(original):
            @functools.wraps(original)
            def replacement(*args):
                random_source[0].context.python_random.random()
                return original(*args)

            return replacement

        random_source = []
        capacity = Carriage.capacity
        replacements = {
            "wrapped unloading": (
                Mediator,
                "get_unloading_candidates_for_metro",
                drawing_wrapper(Mediator.get_unloading_candidates_for_metro),
            ),
            "wrapped carriage capacity": (
                Carriage,
                "capacity",
                property(drawing_wrapper(capacity.fget)),
            ),
        }
        for name, (owner, attribute, replacement) in replacements.items():
            with self.subTest(replaced=name):
                mediator, metro, station, nodes = _one_line_game()
                random_source[:] = [mediator]
                metro.carriages.append(Carriage())
                _board(mediator, station, _other_shape(mediator, station))
                with mock.patch.object(owner, attribute, replacement):
                    self._assert_full_snapshot(mediator, metro, station, nodes)

    def test_a_plan_with_a_tuple_node_path_fails_like_the_old_oracle(self):
        # The old oracle's restore rejects a changed plan whose path is no list.
        mediator, metro, station, nodes = _one_line_game()
        _board(
            mediator,
            metro,
            _other_shape(mediator, station),
            TravelPlan((nodes[station],)),
        )
        result = self._assert_full_snapshot(mediator, metro, station, nodes)
        self.assertIs(result[0], TypeError)

    def test_shared_and_unset_plan_fields_are_put_back_after_a_failed_search(self):
        mediator, metro, station, nodes = _one_line_game()
        elsewhere = _other_shape(mediator, station)
        onward = next(s for s in mediator.stations if s is not station)
        shared = TravelPlan([nodes[onward]])
        del shared.next_station
        _board(mediator, metro, elsewhere, shared)
        _board(mediator, metro, elsewhere, shared)
        _board(mediator, station, elsewhere)
        self.assertIsNotNone(_light(mediator, metro, station))

        def failing(*args, **kwargs):
            mediator.context.python_random.random()
            raise RuntimeError("boarding search failed")

        with mock.patch.object(Mediator, "get_boarding_candidates_for_metro", failing):
            result = _assert_same(self, mediator, metro, station, nodes)
        self.assertEqual(result, (RuntimeError, "boarding search failed"))
        self.assertNotIn("next_station", vars(shared))

    def test_overridden_or_foreign_plans_take_the_full_snapshot(self):
        class OtherPlan(TravelPlan):
            pass

        for kind in ("instance override", "subclass"):
            with self.subTest(plan=kind):
                mediator, metro, station, nodes = _one_line_game()
                if kind == "subclass":
                    plan = OtherPlan([nodes[station]])
                else:
                    plan = TravelPlan([])
                    plan.get_next_station = lambda: station
                _board(mediator, metro, _other_shape(mediator, station), plan)
                result = self._assert_full_snapshot(mediator, metro, station, nodes)
                self.assertEqual(result[0], "transfer")

    def test_shipped_boarding_does_not_snapshot_the_query(self):
        seen = []
        real = passenger_capacity._query_snapshot

        def spy(host, metro, station):
            seen.append(host.time_ms)
            return real(host, metro, station)

        outcomes = Counter()

        def counting(host, metro, station, nodes):
            action = ORACLE(host, metro, station, nodes)
            outcomes[None if action is None else action[0]] += 1
            return action

        env = MiniMetroEnv(rules_preset="mm-current-6")
        env.reset(seed=300)
        clock = TurnClock()
        with (
            mock.patch.object(passenger_capacity, "_query_snapshot", spy),
            mock.patch.object(passenger_flow, "pure_service_action", counting),
            mock.patch.object(fleet_validation, "pure_service_action", counting),
        ):
            while not env.mediator.is_game_over and env.mediator.time_ms < 3 * 60_000:
                connect_neighbours(env)
                advance_turn(env, 5_000, clock)
        self.assertGreater(outcomes["board"], 0, outcomes)
        self.assertEqual(seen, [])

    def test_a_replaced_boarding_search_restores_the_plan_mapping(self):
        mediator, metro, station, nodes = _one_line_game()
        elsewhere = _other_shape(mediator, station)
        _board(mediator, station, elsewhere)
        marker = _board(mediator, station, elsewhere, TravelPlan([]))
        original = Mediator.get_stations_for_shape_type
        calls = []

        def clearing(self, shape_type):
            calls.append(shape_type)
            self.travel_plans.clear()
            return original(self, shape_type)

        with mock.patch.object(Mediator, "get_stations_for_shape_type", clearing):
            _assert_same(self, mediator, metro, station, nodes)
        self.assertGreaterEqual(len(calls), 1)
        self.assertIn(marker, mediator.travel_plans)

    def test_overridden_hosts_and_fake_hosts_take_the_full_snapshot(self):
        from tests.game.test_pure_service_restore import Host

        host = Host(lambda host: None)
        self.assertIsNone(_light(host, None, None))
        mediator, metro, station, nodes = _one_line_game()
        self.assertIsNotNone(_light(mediator, metro, station))
        original = mediator.can_board_at_station
        mediator.can_board_at_station = lambda m, s: original(m, s)
        self._assert_full_snapshot(mediator, metro, station, nodes)
        del mediator.can_board_at_station
        metro.has_room = lambda: True
        self._assert_full_snapshot(mediator, metro, station, nodes)

    def test_the_oracle_does_not_search_past_the_first_boarder(self):
        # The oracle only boards the first candidate. Later riders are a route
        # search each, and that search's node memos are not part of the record.
        mediator, metro, station, nodes = _one_line_game()
        path = mediator.paths[0]
        station.passengers.clear()
        other = next(stop for stop in path.stations if stop is not station)
        first = _board(mediator, station, other.shape, TravelPlan([nodes[other]]))
        mediator.travel_plans[first].next_path = path
        second = _board(mediator, station, other.shape)
        for node in nodes.values():
            node.routes.clear()
        before = sum(len(node.routes) for node in nodes.values())

        action = ORACLE(mediator, metro, station, nodes)
        afterwards = sum(len(node.routes) for node in nodes.values())

        self.assertEqual(action, (passenger_capacity.BOARD, first))
        self.assertEqual(
            afterwards,
            before,
            "the oracle searched a rider after the first boarder "
            f"(shipped={service_oracle_guard.boarding_search_is_shipped(mediator)}, "
            f"light={_light(mediator, metro, station) is not None}, "
            f"memos {before}->{afterwards})",
        )
        found = mediator.get_boarding_candidates_for_metro(
            metro, station, nodes, mutate_travel_plans=False
        )
        self.assertEqual(found[0], first)
        self.assertIn(second, found)
        self.assertGreater(
            sum(len(node.routes) for node in nodes.values()),
            before,
            "the later rider never needed a route search",
        )

    def test_the_oracle_searches_until_it_finds_a_boarder(self):
        mediator, metro, station, nodes = _one_line_game()
        path = mediator.paths[0]
        station.passengers.clear()
        others = [stop for stop in path.stations if stop is not station]
        self.assertGreaterEqual(len(others), 2)
        first = _board(mediator, station, others[0].shape)
        _board(mediator, station, others[1].shape)
        for node in nodes.values():
            node.routes.clear()

        action = ORACLE(mediator, metro, station, nodes)

        self.assertEqual(action, (passenger_capacity.BOARD, first))
        self.assertEqual(sum(len(node.routes) for node in nodes.values()), 1)
        mediator.get_boarding_candidates_for_metro(
            metro, station, nodes, mutate_travel_plans=False
        )
        self.assertGreater(sum(len(node.routes) for node in nodes.values()), 1)

    def test_an_unchanged_stop_does_not_rerun_the_oracle(self):
        mediator, metro, station, nodes = _one_line_game()
        path = mediator.paths[0]
        station.passengers.clear()
        other = next(stop for stop in path.stations if stop is not station)
        _board(mediator, station, other.shape, TravelPlan([nodes[other]]))
        mediator.travel_plans[next(iter(station.passengers))].next_path = path
        calls = []
        real = passenger_capacity.pure_service_action

        def counting(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        with mock.patch.object(passenger_capacity, "pure_service_action", counting):
            first = passenger_capacity.reconcile_service_action(
                mediator, metro, station, nodes
            )
            metro.boarding_progress_ms = 3
            second = passenger_capacity.reconcile_service_action(
                mediator, metro, station, nodes
            )
            self.assertEqual(len(calls), 1)
            self.assertIs(first, second)
            self.assertEqual(metro.boarding_progress_ms, 3)
            mediator.context.python_random.random()
            passenger_capacity.reconcile_service_action(mediator, metro, station, nodes)
            self.assertEqual(len(calls), 2)
            station.passengers.append(Passenger(other.shape))
            passenger_capacity.reconcile_service_action(mediator, metro, station, nodes)
            self.assertEqual(len(calls), 3)

    def test_an_unchanged_approach_does_not_rerun_the_oracle(self):
        mediator, metro, station, nodes = _one_line_game()
        path = mediator.paths[0]
        station.passengers.clear()
        other = next(stop for stop in path.stations if stop is not station)
        _board(mediator, station, other.shape, TravelPlan([nodes[other]]))
        mediator.travel_plans[next(iter(station.passengers))].next_path = path
        calls = []
        real = passenger_flow.pure_service_action

        def counting(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        with mock.patch.object(passenger_flow, "pure_service_action", counting):
            first = mediator.should_stop_at_next_station(metro, nodes)
            second = mediator.should_stop_at_next_station(metro, nodes)
            self.assertTrue(first)
            self.assertIs(first, second)
            self.assertEqual(len(calls), 1, "the approach asked the oracle twice")
            mediator.context.python_random.random()
            mediator.should_stop_at_next_station(metro, nodes)
            self.assertEqual(len(calls), 2)
            station.passengers.append(Passenger(other.shape))
            mediator.should_stop_at_next_station(metro, nodes)
            self.assertEqual(len(calls), 3)

    def test_restoring_the_rng_keeps_the_stop_answer(self):
        mediator, metro, station, nodes = _one_line_game()
        path = mediator.paths[0]
        station.passengers.clear()
        other = next(stop for stop in path.stations if stop is not station)
        _board(mediator, station, other.shape, TravelPlan([nodes[other]]))
        mediator.travel_plans[next(iter(station.passengers))].next_path = path
        calls = []
        real = passenger_flow.pure_service_action

        def counting(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        rng = mediator.context.python_random
        with mock.patch.object(passenger_flow, "pure_service_action", counting):
            self.assertTrue(mediator.should_stop_at_next_station(metro, nodes))
            saved = rng.getstate()
            rng.random()
            moved = rng.getstate()
            rng.setstate(saved)
            mediator.should_stop_at_next_station(metro, nodes)
            self.assertEqual(len(calls), 1, "restoring the RNG asked the oracle again")
            rng.setstate(moved)
            mediator.should_stop_at_next_station(metro, nodes)
            self.assertEqual(len(calls), 2, "a different RNG state reused the answer")


if __name__ == "__main__":
    unittest.main()
