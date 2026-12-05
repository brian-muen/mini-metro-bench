"""Overcrowding timer and grace-period contracts (mm-current-7).

Ring full at 45 s, game over after a further 2 s grace; frozen while a train is
stopped at the station; recovery drops the grace at once; the weekly upgrade
choice gives each overcrowded station at least 5 s more; game over is checked
once per in-game hour.
"""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import overcrowding_original as oc

HOUR_MS = 20000 / 24


def make_host(waiting=7):
    station = SimpleNamespace(passengers=[object()] * waiting, overcrowding_ms=0)
    return SimpleNamespace(
        stations=[station],
        metros=[],
        time_ms=0,
        is_game_over=False,
        overcrowded_station=None,
        station_overcrowding_limit_ms=45000,
        overcrowding_threshold=lambda s: 6,
    )


def run(host, ms, dt=16):
    for _ in range(round(ms / dt)):
        host.time_ms += dt
        oc.update(host, dt, threshold=host.overcrowding_threshold)
        if host.is_game_over:
            return


class OriginalOvercrowdingTest(unittest.TestCase):
    def test_the_ring_fills_at_45_s_and_the_game_ends_after_2_s_grace(self):
        host = make_host()
        run(host, 46500)
        self.assertFalse(host.is_game_over)
        self.assertEqual(oc.ring_fraction(host, host.stations[0]), 1.0)
        run(host, 1000 + HOUR_MS)
        self.assertTrue(host.is_game_over)
        self.assertIs(host.overcrowded_station, host.stations[0])

    def test_a_station_at_capacity_is_not_overcrowded(self):
        host = make_host(waiting=6)
        run(host, 60000)
        self.assertFalse(host.is_game_over)
        self.assertEqual(host.stations[0].overcrowding_ms, 0)

    def test_a_train_stopped_at_the_station_freezes_the_timer(self):
        host = make_host()
        run(host, 10000)
        before = host.stations[0].overcrowding_ms
        host.metros = [SimpleNamespace(current_station=host.stations[0])]
        run(host, 30000)
        self.assertEqual(host.stations[0].overcrowding_ms, before)

    def test_recovery_drops_the_grace_and_counts_back_at_the_same_rate(self):
        host = make_host()
        run(host, 46500)
        host.stations[0].passengers = [object()] * 6
        run(host, 16)
        self.assertEqual(host.stations[0].overcrowding_ms, 45000 - 16)
        run(host, 45000)
        self.assertEqual(host.stations[0].overcrowding_ms, 0)
        self.assertFalse(oc.timer_active(host.stations[0]))

    def test_the_weekly_choice_gives_every_overcrowded_station_5_s(self):
        host = make_host()
        run(host, 44000)
        oc.start_week(host)
        run(host, 4500)
        self.assertFalse(host.is_game_over)  # 48.5 s would be over without it
        run(host, 1000 + HOUR_MS)
        self.assertTrue(host.is_game_over)

    def test_a_station_with_time_to_spare_keeps_its_grace(self):
        host = make_host()
        run(host, 10000)
        oc.start_week(host)
        self.assertEqual(host.stations[0].overcrowding_grace_ms, 2000)

    def test_game_over_is_only_checked_on_an_hour_boundary(self):
        host = make_host()
        run(host, 46000)
        host.stations[0].overcrowding_ms = 47000  # expired
        oc.update(host, 0, threshold=host.overcrowding_threshold)
        self.assertFalse(host.is_game_over)  # no hour boundary crossed yet
        run(host, HOUR_MS + 16)
        self.assertTrue(host.is_game_over)


if __name__ == "__main__":
    unittest.main()
