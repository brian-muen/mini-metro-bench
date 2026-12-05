from __future__ import annotations

import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

from config import (
    screen_color,
    screen_height,
    screen_width,
    station_color,
    station_size,
)
from entity.station import Station
from geometry.circle import Circle
from geometry.point import Point
from rendering.palette import TIMER_COLOR, TIMER_RADIUS_FACTOR

pygame.init()

_CENTER = (100, 100)
_LIMIT_MS = 40_000


def _render(overcrowding_ms: int, limit_ms: int | None = _LIMIT_MS) -> pygame.Surface:
    surface = pygame.Surface((200, 200))
    surface.fill(screen_color)
    station = Station(Circle(station_color, station_size), Point(*_CENTER))
    station.overcrowding_ms = overcrowding_ms
    station.draw(surface, current_time_ms=0, overcrowding_limit_ms=limit_ms)
    return surface


def _ring_point(surface: pygame.Surface, dx: int, dy: int) -> tuple[int, int, int]:
    radius = round(station_size * TIMER_RADIUS_FACTOR) - 3
    color = surface.get_at((_CENTER[0] + dx * radius, _CENTER[1] + dy * radius))
    return tuple(color)[:3]


class TestOvercrowdingWedge(unittest.TestCase):
    def test_half_full_timer_fills_clockwise_from_twelve_oclock(self) -> None:
        surface = _render(_LIMIT_MS // 2)

        self.assertEqual(_ring_point(surface, 1, 0), TIMER_COLOR)
        self.assertNotEqual(_ring_point(surface, -1, 0), TIMER_COLOR)

    def test_ring_stays_visible_during_an_unlock_blink(self) -> None:
        surface = pygame.Surface((200, 200))
        surface.fill(screen_color)
        station = Station(Circle(station_color, station_size), Point(*_CENTER))
        station.overcrowding_ms = _LIMIT_MS // 2
        station.start_unlock_blink(0)
        hidden_ms = next(
            t for t in range(0, 5_000) if not station.is_unlock_blink_visible(t)
        )

        station.draw(
            surface, current_time_ms=hidden_ms, overcrowding_limit_ms=_LIMIT_MS
        )

        self.assertEqual(_ring_point(surface, 1, 0), TIMER_COLOR)

    def test_real_timer_shows_immediately_and_is_a_full_disc_at_the_limit(self) -> None:
        early = _render(_LIMIT_MS // 20)
        self.assertEqual(_ring_point(early, 0, -1), TIMER_COLOR)
        self.assertNotEqual(_ring_point(early, 1, 0), TIMER_COLOR)

        full = _render(_LIMIT_MS)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.assertEqual(_ring_point(full, dx, dy), TIMER_COLOR)

    def test_calm_station_draws_no_wedge(self) -> None:
        surface = _render(0)

        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.assertEqual(_ring_point(surface, dx, dy), screen_color)

    def test_without_a_limit_the_ring_is_not_drawn(self) -> None:
        surface = _render(_LIMIT_MS // 2, limit_ms=None)

        self.assertEqual(_ring_point(surface, 1, 0), screen_color)


class TestRendererOvercrowdingWiring(unittest.TestCase):
    def _draw_live_game(self, rule: str) -> tuple[pygame.Surface, Station]:
        from mediator import Mediator
        from rendering.game_renderer import GameRenderer

        mediator = Mediator(seed=21)
        mediator.game_over_rule = rule
        station = mediator.stations[0]
        station.overcrowding_ms = mediator.station_overcrowding_limit_ms // 2
        surface = pygame.Surface((screen_width, screen_height))
        GameRenderer().draw(surface, mediator)
        return surface, station

    def _right_of(self, surface: pygame.Surface, station: Station):
        radius = round(station.size * TIMER_RADIUS_FACTOR) - 3
        point = (round(station.position.left) + radius, round(station.position.top))
        return tuple(surface.get_at(point))[:3]

    def test_live_overcrowding_game_draws_the_station_ring(self) -> None:
        surface, station = self._draw_live_game("overcrowding")

        self.assertEqual(self._right_of(surface, station), TIMER_COLOR)

    def test_legacy_rule_game_draws_no_wedge(self) -> None:
        surface, station = self._draw_live_game("overdue_passengers")

        self.assertNotEqual(self._right_of(surface, station), TIMER_COLOR)


if __name__ == "__main__":
    unittest.main()
