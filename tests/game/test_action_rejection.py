import dataclasses
import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from action_rejection import explain_rejection
from env import MiniMetroEnv
from harness.game import advance_turn, new_env
from maps import resolve_map
from mediator import Mediator

UNPINPOINTED = "internal consistency check"


class RejectionCase(unittest.TestCase):
    def setUp(self) -> None:
        self.env = MiniMetroEnv()
        self.env.reset(seed=3)

    def reject(self, action) -> str:
        """Apply ``action``, require a rejection, and return its reason."""
        _, _, _, info = self.env.step(action)
        self.assertFalse(info["action_ok"], action)
        reason = info["rejection"]
        self.assertIsInstance(reason, str)
        self.assertNotIn(UNPINPOINTED, reason)
        return reason

    def accept(self, action) -> None:
        _, _, _, info = self.env.step(action)
        self.assertTrue(info["action_ok"], action)
        self.assertNotIn("rejection", info)


class TestMalformedActions(RejectionCase):
    def test_unknown_type_lists_known_types(self) -> None:
        reason = self.reject({"type": "teleport"})
        self.assertIn("'teleport'", reason)
        self.assertIn("create_path", reason)

    def test_non_object_action(self) -> None:
        self.assertIn("JSON object", self.reject(["create_path"]))

    def test_game_over_says_so(self) -> None:
        self.env.mediator.is_game_over = True
        _, _, done, info = self.env.step({"type": "noop"})
        self.assertTrue(done)
        self.assertIn("game is over", info["rejection"])


class TestCreateAndRemove(RejectionCase):
    def test_bad_station_index_names_valid_range(self) -> None:
        reason = self.reject({"type": "create_path", "stations": [0, 9]})
        self.assertIn("9", reason)
        self.assertIn("S0..S2", reason)

    def test_too_few_stations(self) -> None:
        self.assertIn(
            "at least 2", self.reject({"type": "create_path", "stations": [0]})
        )

    def test_loop_must_be_boolean(self) -> None:
        reason = self.reject({"type": "create_path", "stations": [0, 1], "loop": "yes"})
        self.assertIn("'loop'", reason)

    def test_no_free_line_slot_suggests_alternatives(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1]})
        reason = self.reject({"type": "create_path", "stations": [1, 2]})
        self.assertIn("no free line slot", reason)
        self.assertIn("1 of 1", reason)
        self.assertIn("buy_line", reason)

    def test_remove_missing_line(self) -> None:
        reason = self.reject({"type": "remove_path", "path_index": 2})
        self.assertIn("line index 2 does not exist", reason)
        self.assertIn("no lines yet", reason)
        self.assertIn("'path_index'", self.reject({"type": "remove_path"}))


class TestBuyLine(RejectionCase):
    def test_not_enough_credits_names_price_and_balance(self) -> None:
        reason = self.reject({"type": "buy_line"})
        self.assertIn("costs 90", reason)
        self.assertIn("you have 0", reason)

    def test_slots_bought_in_order(self) -> None:
        reason = self.reject({"type": "buy_line", "path_index": 2})
        self.assertIn("next one is path_index 1", reason)


class TestFleet(RejectionCase):
    def test_fleet_action_without_line(self) -> None:
        reason = self.reject({"type": "assign_locomotive", "path_index": 0})
        self.assertIn("line index 0 does not exist", reason)

    def test_no_spare_locomotive(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        for _ in range(self.env.mediator.num_metros):
            self.accept({"type": "assign_locomotive", "path_index": 0})
        reason = self.reject({"type": "assign_locomotive", "path_index": 0})
        self.assertIn("no spare locomotive", reason)

    def test_carriage_needs_a_locomotive_and_detach_needs_a_carriage(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1]})
        reason = self.reject({"type": "attach_carriage", "path_index": 0})
        self.assertIn("no locomotive to attach", reason)
        reason = self.reject({"type": "detach_carriage", "path_index": 0})
        self.assertIn("has a carriage attached", reason)
        reason = self.reject({"type": "unassign_locomotive", "path_index": 0})
        self.assertIn("no locomotive to unassign", reason)


class TestReplacePath(RejectionCase):
    def test_repeated_station(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1]})
        reason = self.reject(
            {"type": "replace_path", "path_index": 0, "stations": [0, 1, 0]}
        )
        self.assertIn("repeats a station", reason)

    def test_train_on_a_removed_stretch_seed0_regression(self) -> None:
        # Seed 0, first valid Sonnet 5.5 run: inserting S4 mid-line at turn 30 was
        # rejected with no reason while appending it was accepted next turn.
        # The recorded run predates the weekly calendar (which would freeze it at 20 s).
        env = new_env(0, None, weekly_offers=False)
        env.mediator.line_geometry = "straight"  # recorded on straight lines
        recorded = {
            1: [
                {"type": "create_path", "stations": [1, 2, 0], "loop": False},
                {"type": "assign_locomotive", "path_index": 0},
            ],
            5: [{"type": "assign_locomotive", "path_index": 0}],
            9: [
                {
                    "type": "replace_path",
                    "path_index": 0,
                    "stations": [3, 1, 2, 0],
                    "loop": False,
                }
            ],
            12: [{"type": "attach_carriage", "path_index": 0}],
            22: [{"type": "attach_carriage", "path_index": 0}],
        }
        for turn in range(1, 30):
            for action in recorded.get(turn, []):
                self.assertTrue(env.step(action)[3]["action_ok"], (turn, action))
            advance_turn(env, 5_000)
        insert = {
            "type": "replace_path",
            "path_index": 0,
            "stations": [3, 1, 2, 4, 0],
            "loop": False,
        }
        _, _, _, info = env.step(insert)
        self.assertFalse(info["action_ok"])
        self.assertIn("a train on L0 is travelling from S0 to S2", info["rejection"])
        append = dict(insert, stations=[3, 1, 2, 0, 4])
        self.assertTrue(env.step(append)[3]["action_ok"])

    def test_tunnel_budget(self) -> None:
        river_without_tunnels = dataclasses.replace(
            resolve_map("river", 1), tunnel_budget=0
        )
        self.env.mediator = Mediator(seed=0, map_definition=river_without_tunnels)
        # S2 is on the left bank and S0/S1 on the right for this seed.
        reason = self.reject({"type": "create_path", "stations": [0, 2]})
        self.assertIn("crosses water", reason)
        self.assertIn("0 tunnel(s) left", reason)


class TestReviewRegressions(RejectionCase):
    def test_tunnel_reason_uses_the_route_the_game_draws(self) -> None:
        # Codex review: the reason names the route as drawn. [0, 2, 1] crosses the
        # river twice, so a 1-tunnel river rejects it while [0, 2] (once) fits.
        # (The original case, [0, 2, 1, 2], now repeats a station and is refused
        # for that first.)
        one_tunnel = dataclasses.replace(resolve_map("river", 1), tunnel_budget=1)
        self.env.mediator = Mediator(seed=0, map_definition=one_tunnel)
        reason = self.reject({"type": "create_path", "stations": [0, 2, 1]})
        self.assertIn("drawn as [0, 2, 1]", reason)
        self.assertIn("crosses water", reason)
        self.accept({"type": "create_path", "stations": [0, 2]})

    def test_attach_when_every_train_is_queued_to_leave(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1]})
        self.accept({"type": "assign_locomotive", "path_index": 0})
        for _ in range(6):
            self.env.step({"type": "noop"}, dt_ms=17)
        self.accept({"type": "unassign_locomotive", "path_index": 0})
        self.assertTrue(self.env.mediator.paths[0].metros[0].is_unassignment_queued)
        reason = self.reject({"type": "attach_carriage", "path_index": 0})
        self.assertIn("queued to leave", reason)


class TestTrainLocationIsNamedFromItsMatchKey(RejectionCase):
    def test_train_stopped_mid_line_names_its_arrival_stretch(self) -> None:
        # Claude review: a train dwelling at an intermediate station sits on a
        # padding segment, which the first message misread as a line-end turnaround.
        self.accept({"type": "create_path", "stations": [1, 2, 0]})
        self.accept({"type": "assign_locomotive", "path_index": 0})
        mediator = self.env.mediator
        for _ in range(4000):
            self.env.step({"type": "noop"}, dt_ms=17)
            if mediator.metros[0].current_station is mediator.stations[2]:
                break
        else:
            self.fail("train never reached S2")
        reason = self.reject(
            {"type": "replace_path", "path_index": 0, "stations": [1, 0, 2]}
        )
        self.assertIn("stopped at S2 after arriving from S1", reason)
        self.assertNotIn("turnaround", reason)


class TestRepeatedStations(RejectionCase):
    """A line visits each station once: the only loop a line
    makes is ending on its first station."""

    def setUp(self) -> None:
        self.env = MiniMetroEnv(rules_preset="mm-current-12")
        self.env.reset(seed=0)
        self.env.mediator.tunnel_bonus = 10

    def test_create_path_refuses_a_station_twice(self) -> None:
        reason = self.reject({"type": "create_path", "stations": [0, 1, 2, 1]})
        self.assertIn("route [0, 1, 2, 1] repeats a station", reason)
        self.assertIn("a loop may end on its first station", reason)
        self.assertEqual(self.env.mediator.paths, [])

    def test_ending_on_the_first_station_still_closes_a_loop(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1, 2, 0]})
        self.assertTrue(self.env.mediator.paths[0].is_looped)


class TestLegacyStep(RejectionCase):
    def test_legacy_create_path_rejection_is_explained(self) -> None:
        self.accept({"type": "create_path", "stations": [0, 1]})
        _, _, _, info = self.env.step_legacy_auto_assignment(
            {"type": "create_path", "stations": [1, 2]}
        )
        self.assertFalse(info["action_ok"])
        self.assertIn("no free line slot", info["rejection"])


class TestExplainerNeverRaises(unittest.TestCase):
    def test_internal_failure_becomes_an_explicit_reason(self) -> None:
        class Broken:
            is_game_over = False

            @property
            def paths(self):
                raise RuntimeError("corrupt host")

        reason = explain_rejection(Broken(), {"type": "remove_path", "path_index": 0})
        self.assertIn("could not be determined", reason)
        self.assertIn("RuntimeError: corrupt host", reason)
        # Unknown cause: never claim that no input change can fix it.
        self.assertNotIn("no input change", reason)


class TestExplainerIsReadOnly(unittest.TestCase):
    @staticmethod
    def _snapshot(env: MiniMetroEnv) -> tuple:
        mediator = env.mediator
        context = mediator.context
        trains = [
            (m.current_segment_idx, m.is_forward, id(m.current_segment), m.position)
            for m in mediator.metros
        ]
        plans = {
            id(p): (id(plan.next_station), plan.next_station_idx, len(plan.node_path))
            for p, plan in mediator.travel_plans.items()
        }
        return (
            env.observe()["structured"],
            context.python_random.getstate(),
            context.numpy_random.bit_generator.state,
            trains,
            plans,
            [list(path.stations) for path in mediator.paths],
        )

    def test_explaining_does_not_change_the_game_or_its_rng(self) -> None:
        env = MiniMetroEnv()
        env.reset(seed=3)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "assign_locomotive", "path_index": 0})
        for _ in range(120):
            env.step({"type": "noop"}, dt_ms=17)
        before = self._snapshot(env)
        for action in (
            {"type": "replace_path", "path_index": 0, "stations": [2, 1, 0]},
            {"type": "create_path", "stations": [0, 2, 1, 2]},
            {"type": "attach_carriage", "path_index": 0},
            {"type": "buy_line"},
        ):
            explain_rejection(env.mediator, action)
        self.assertEqual(self._snapshot(env), before)


if __name__ == "__main__":
    unittest.main()
