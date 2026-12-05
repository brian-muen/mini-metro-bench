"""The Interchange upgrade's mechanics: per-station threshold, capacity, 4x service."""

from __future__ import annotations

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

import interchange
from config import (
    interchange_boarding_speed_multiplier,
    interchange_overcrowding_threshold,
    interchange_station_capacity,
    station_capacity,
)
from entity.passenger import Passenger
from env import MiniMetroEnv
from mediator import Mediator
from rendering.station_painter import paint_station


def _fill(mediator: Mediator, station, count: int) -> None:
    other = next(s for s in mediator.stations if s is not station)
    while len(station.passengers) < count:
        rider = Passenger(other.shape)
        station.add_passenger(rider)
        mediator.passengers.append(rider)


class TestUserDecidedNumbers(unittest.TestCase):
    def test_threshold_speed_and_normal_baseline(self) -> None:
        self.assertEqual(interchange_overcrowding_threshold, 18)
        self.assertEqual(interchange_boarding_speed_multiplier, 4)
        self.assertEqual(Mediator(seed=1).station_overcrowding_threshold, 6)

    def test_provisional_slot_capacity_exceeds_the_threshold(self) -> None:
        # Without room above the 18-passenger threshold the station could never overcrowd.
        self.assertGreater(
            interchange_station_capacity, interchange_overcrowding_threshold
        )
        self.assertGreater(interchange_station_capacity, station_capacity)


class TestPlacement(unittest.TestCase):
    def test_place_sets_flag_capacity_and_spends_inventory(self) -> None:
        mediator = Mediator(seed=1)
        mediator.interchange_inventory = 1
        interchange.place(mediator, 1)
        station = mediator.stations[1]
        self.assertTrue(station.is_interchange)
        self.assertEqual(station.capacity, interchange_station_capacity)
        self.assertEqual(mediator.interchange_inventory, 0)
        self.assertEqual(mediator.stations[0].capacity, station_capacity)

    def test_misuse_raises_named_errors(self) -> None:
        mediator = Mediator(seed=1)
        with self.assertRaisesRegex(ValueError, "no Interchange in inventory"):
            interchange.place(mediator, 0)
        mediator.interchange_inventory = 2
        interchange.place(mediator, 0)
        with self.assertRaisesRegex(ValueError, "station index 0 cannot take"):
            interchange.place(mediator, 0)
        with self.assertRaisesRegex(ValueError, "station index 99 cannot take"):
            interchange.place(mediator, 99)
        self.assertEqual(mediator.interchange_inventory, 1)


class TestPerStationOvercrowding(unittest.TestCase):
    def test_a_normal_station_overcrowds_above_six(self) -> None:
        mediator = Mediator(seed=1)
        station = mediator.stations[0]
        _fill(mediator, station, 6)
        mediator.update_waiting_and_game_over(1_000)
        self.assertEqual(station.overcrowding_ms, 0)
        _fill(mediator, station, 7)
        mediator.update_waiting_and_game_over(1_000)
        self.assertEqual(station.overcrowding_ms, 1_000)

    def test_an_interchange_overcrowds_only_above_eighteen(self) -> None:
        mediator = Mediator(seed=1)
        mediator.interchange_inventory = 1
        interchange.place(mediator, 0)
        station = mediator.stations[0]
        _fill(mediator, station, 18)
        mediator.update_waiting_and_game_over(1_000)
        self.assertEqual(station.overcrowding_ms, 0)
        _fill(mediator, station, 19)
        mediator.update_waiting_and_game_over(1_000)
        self.assertEqual(station.overcrowding_ms, 1_000)
        mediator.update_waiting_and_game_over(500)
        self.assertEqual(station.overcrowding_ms, 1_500)

    def test_the_timer_recedes_once_an_interchange_is_back_at_eighteen(self) -> None:
        mediator = Mediator(seed=1)
        mediator.interchange_inventory = 1
        interchange.place(mediator, 0)
        station = mediator.stations[0]
        _fill(mediator, station, 19)
        mediator.update_waiting_and_game_over(2_000)
        station.passengers.pop()
        mediator.update_waiting_and_game_over(500)
        self.assertEqual(station.overcrowding_ms, 1_500)

    def test_an_interchange_ends_the_game_only_at_the_same_limit(self) -> None:
        mediator = Mediator(seed=1)
        mediator.interchange_inventory = 1
        interchange.place(mediator, 0)
        station = mediator.stations[0]
        _fill(mediator, station, 19)
        mediator.update_waiting_and_game_over(mediator.station_overcrowding_limit_ms)
        self.assertTrue(mediator.is_game_over)
        self.assertIs(mediator.overcrowded_station, station)

    def test_an_interchange_holds_more_than_a_normal_station(self) -> None:
        mediator = Mediator(seed=1)
        mediator.interchange_inventory = 1
        interchange.place(mediator, 0)
        _fill(mediator, mediator.stations[0], interchange_station_capacity)
        self.assertFalse(mediator.stations[0].has_room())
        self.assertEqual(
            len(mediator.stations[0].passengers), interchange_station_capacity
        )


def _loop_env(
    interchange_at_stop: bool, line_geometry: str = "straight"
) -> tuple[MiniMetroEnv, int]:
    """A seeded loop with its train stopped at a station holding 4 waiting riders;
    returns the env and the ms the train needed to board them all."""

    env = MiniMetroEnv(dt_ms=17, weekly_offers=True, line_geometry=line_geometry)
    env.reset(seed=3)
    mediator = env.mediator
    env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
    env.step({"type": "assign_locomotive", "path_index": 0})
    metro = mediator.metros[0]
    for _ in range(3000):
        env.step({"type": "noop"})
        if metro.current_station is not None:
            break
    stop = metro.current_station
    assert stop is not None
    if interchange_at_stop:
        mediator.interchange_inventory = 1
        index = mediator.stations.index(stop)
        _, _, _, info = env.step({"type": "place_interchange", "station_index": index})
        assert info["action_ok"], info
    destination = next(s for s in mediator.stations if s.shape.type != stop.shape.type)
    for _ in range(4):
        rider = Passenger(destination.shape)
        stop.add_passenger(rider)
        mediator.passengers.append(rider)
    started = mediator.time_ms
    for _ in range(2000):
        env.step({"type": "noop"})
        if not stop.passengers:
            break
    assert not stop.passengers
    return env, mediator.time_ms - started


class TestBoardingSpeed(unittest.TestCase):
    def test_an_interchange_loads_four_times_faster(self) -> None:
        _, normal_ms = _loop_env(False)
        _, fast_ms = _loop_env(True)
        # 4 riders x 500 ms vs 4 x 125 ms, plus at most a tick of rounding each.
        self.assertGreaterEqual(normal_ms, 2_000)
        self.assertLess(fast_ms, 700)
        self.assertGreaterEqual(normal_ms / fast_ms, 3.5)

    def test_an_interchange_loads_four_times_faster_on_octilinear_lines(self) -> None:
        normal_env, normal_ms = _loop_env(False, "octilinear")
        fast_env, fast_ms = _loop_env(True, "octilinear")
        for env in (normal_env, fast_env):
            segments = env.mediator.paths[0].segments
            self.assertTrue(any(s.is_bent for s in segments), "the loop really bends")
        self.assertGreaterEqual(normal_ms, 2_000)
        self.assertLess(fast_ms, 700)
        self.assertGreaterEqual(normal_ms / fast_ms, 3.5)

    def test_service_progress_stays_in_normal_millisecond_units(self) -> None:
        # boarding_progress_ms/stop_time_remaining_ms keep their saved/checkpointed
        # meaning (progress < 500, remaining = 500 - progress) at an Interchange.
        env, _ = _loop_env(True)
        mediator = env.mediator
        metro = mediator.metros[0]
        interval = metro.boarding_time_per_passenger_ms
        for _ in range(600):
            env.step({"type": "noop"})
            self.assertTrue(0 <= metro.boarding_progress_ms < interval)
            if metro.boarding_progress_ms:
                self.assertEqual(
                    metro.stop_time_remaining_ms, interval - metro.boarding_progress_ms
                )


class TestRendering(unittest.TestCase):
    def _paint(self, station) -> pygame.Surface:
        surface = pygame.Surface((200, 200))
        surface.fill((255, 255, 255))
        station.position.left, station.position.top = 100, 100
        paint_station(surface, station)
        return surface

    def test_an_interchange_is_marked_with_a_ring(self) -> None:
        mediator = Mediator(seed=1)
        station = mediator.stations[0]
        plain = pygame.image.tobytes(self._paint(station), "RGB")
        station.is_interchange = True
        ringed_surface = self._paint(station)
        self.assertNotEqual(plain, pygame.image.tobytes(ringed_surface, "RGB"))
        ring_x = 100 + round(station.size * 1.45)
        self.assertEqual(
            tuple(ringed_surface.get_at((ring_x - 2, 100)))[:3], (44, 40, 38)
        )


if __name__ == "__main__":
    unittest.main()
