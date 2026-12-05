"""``MiniMetroEnv.step_noop`` is ``step({"type": "noop"})`` minus the observation.

Two seeded games are driven identically, one ticking with ``step`` and one with
``step_noop``; every tick's reward, done flag and info must match, and so must
the state digests, the recorded calls and the final observation, through game
over and past it.
"""

import json
import os
import re
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from env import MiniMetroEnv
from harness.records.record import dumps_record
from harness.records.recorder import RecordingEnv
from interchange import overcrowding_threshold
from state_digest import _ENTITY_ID, state_digest
from tests.game.scripted_line_driver import connect_neighbours

TICK_MS = 16


def _observation(env):
    """The structured observation with run-random entity ids made ordinal."""

    text = json.dumps(env.observe()["structured"], default=repr)
    ordinals = {}
    return _ENTITY_ID.sub(
        lambda match: ordinals.setdefault(match.group(0), f"#{len(ordinals)}"), text
    )


def _pair(preset, seed):
    games = []
    for _ in range(2):
        env = RecordingEnv(MiniMetroEnv(rules_preset=preset), checkpoint_every=500)
        env.reset(seed=seed)
        games.append(env)
    return games


class StepNoopTest(unittest.TestCase):
    def _compare(self, preset, seed, limit_ms):
        stepped, nooped = _pair(preset, seed)
        ticks = 0
        after_game_over = 0
        while after_game_over < 3 and stepped.mediator.time_ms < limit_ms:
            if ticks % 300 == 0:
                connect_neighbours(stepped)
                connect_neighbours(nooped)
            _, reward, done, info = stepped.step({"type": "noop"}, TICK_MS)
            self.assertEqual(
                nooped.step_noop(TICK_MS),
                (reward, done, info),
                f"tick {ticks} of {preset} seed {seed} differs",
            )
            if ticks % 500 == 0:
                self.assertEqual(
                    state_digest(nooped.mediator), state_digest(stepped.mediator)
                )
            after_game_over += done
            ticks += 1
        self.assertEqual(state_digest(nooped.mediator), state_digest(stepped.mediator))
        self.assertEqual(_observation(nooped), _observation(stepped))
        self.assertEqual(dumps_record(nooped.record()), dumps_record(stepped.record()))
        return stepped.mediator.is_game_over, ticks

    def test_london_game_matches_step_through_game_over(self):
        game_over, ticks = self._compare("mm-current-6", 300, limit_ms=600_000)
        self.assertTrue(game_over, "the scripted London game should end")
        self.assertGreater(ticks, 10_000)

    def test_classic_game_matches_step(self):
        _, ticks = self._compare("mm-current-1", 7, limit_ms=120_000)
        self.assertGreater(ticks, 5_000)

    def test_a_game_over_noop_is_rejected_like_step(self):
        stepped, nooped = _pair("mm-current-1", 3)
        for env in (stepped, nooped):
            env.mediator.is_game_over = True
        _, reward, done, info = stepped.step({"type": "noop"}, TICK_MS)
        self.assertFalse(info["action_ok"])
        self.assertIn("rejection", info)
        self.assertEqual(nooped.step_noop(TICK_MS), (reward, done, info))

    def test_an_overflowing_tick_raises_and_records_like_step(self):
        # One 2**64 ms tick on an overcrowded station pushes its timer past
        # int64, which only the observation converts; step raises there before
        # reward bookkeeping and records nothing, so step_noop must too.
        outcomes = []
        for tick in (
            lambda env: env.step({"type": "noop"}, 2**64),
            lambda env: env.step_noop(2**64),
        ):
            env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-1"))
            env.reset(seed=7)
            mediator = env.mediator
            while not any(
                len(station.passengers) > overcrowding_threshold(mediator, station)
                for station in mediator.stations
            ):
                if mediator.is_week_boundary_pending:
                    env.step({"type": "choose_offer", "offer_index": 0}, 0)
                env.step({"type": "noop"}, 1000)
            calls = len(env.record().calls)
            with self.assertRaises(OverflowError) as raised:
                tick(env)
            outcomes.append(
                (
                    str(raised.exception),
                    len(env.record().calls) - calls,
                    (env.env.last_deliveries, env.env.last_line_credits),
                    state_digest(mediator),
                )
            )
        self.assertEqual(outcomes[1], outcomes[0])
        self.assertEqual(outcomes[0][1], 0)

    def test_recording_rejects_bad_calls_like_step(self):
        env = RecordingEnv(MiniMetroEnv(rules_preset="mm-current-1"))
        with self.assertRaisesRegex(ValueError, r"reset\(seed=<int>\) before step"):
            env.step_noop(TICK_MS)
        env.reset(seed=1)
        for bad in (-1, 1.5, "16"):
            with self.subTest(dt_ms=bad):
                with self.assertRaises(ValueError) as expected:
                    env.step({"type": "noop"}, bad)
                with self.assertRaisesRegex(
                    ValueError, re.escape(str(expected.exception))
                ):
                    env.step_noop(bad)


if __name__ == "__main__":
    unittest.main()
