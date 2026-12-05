"""Pixel contracts for the Mini Metro look (rendering only, no gameplay)."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

import config
from entity.metro import Metro
from entity.passenger import Passenger
from entity.station import Station
from geometry.circle import Circle
from geometry.point import Point
from geometry.type import ShapeType
from rendering.layout import VisualPath, VisualSegment
from rendering.network_renderer import NetworkRenderer, terminal_handles
from rendering.palette import (
    INK,
    LINE_PALETTE,
    RIDER_COLOR,
    STATION_FILL,
    TIMER_COLOR,
    display_color,
)
from rendering.terrain_renderer import RIVER_COLOR, clip_to_band, draw_crossings
from utils import get_shape_from_type

BACKGROUND = (*config.screen_color, 255)


def _canvas(size=(240, 200)) -> pygame.Surface:
    surface = pygame.Surface(size, pygame.SRCALPHA, 32)
    surface.fill(BACKGROUND)
    return surface


def _rgb(surface: pygame.Surface, x: float, y: float) -> tuple[int, int, int]:
    return tuple(surface.get_at((round(x), round(y)))[:3])


class TestHollowStations(unittest.TestCase):
    def test_every_station_shape_is_white_inside_with_a_dark_outline(self) -> None:
        for shape_type in ShapeType:
            with self.subTest(shape=shape_type.name):
                shape = get_shape_from_type(
                    shape_type, config.station_color, config.station_size
                )
                station = Station(shape, Point(120, 100))
                surface = _canvas()
                station.draw(surface)
                self.assertEqual(_rgb(surface, 120, 100), STATION_FILL)
                inked = sum(_rgb(surface, x, 100) == INK for x in range(80, 160)) + sum(
                    _rgb(surface, 120, y) == INK for y in range(60, 140)
                )
                self.assertGreater(inked, 4, "a thick ink outline is drawn")
                self.assertNotIn(
                    config.station_color,
                    {_rgb(surface, 120 + dx, 100) for dx in range(-3, 4)},
                    "the interior is no longer solid black",
                )

    def test_waiting_passengers_are_dark_glyphs_right_of_the_station(self) -> None:
        station = Station(Circle(config.station_color, 30), Point(80, 100))
        station.add_passenger(Passenger(Circle(config.passenger_color, 5)))
        surface = _canvas()
        station.draw(surface)
        right = [
            (x, y)
            for x in range(112, 200)
            for y in range(60, 100)
            if _rgb(surface, x, y) == INK
        ]
        below = [
            (x, y)
            for x in range(40, 120)
            for y in range(135, 200)
            if _rgb(surface, x, y) == INK
        ]
        self.assertTrue(right, "the passenger glyph sits right of the station")
        self.assertFalse(below, "nothing is queued below the station any more")


class TestOvercrowdingTimer(unittest.TestCase):
    def _timer_pixels(self, wait_ms: int) -> tuple[int, int]:
        station = Station(Circle(config.station_color, 30), Point(100, 100))
        passenger = Passenger(Circle(config.passenger_color, 5))
        passenger.wait_ms = wait_ms
        station.add_passenger(passenger)
        surface = _canvas()
        station.draw(
            surface,
            current_time_ms=0,
            passenger_max_wait_time_ms=config.passenger_max_wait_time_ms,
            reduced_motion=True,
        )
        right = sum(_rgb(surface, 145, y) == TIMER_COLOR for y in range(80, 120))
        left = sum(_rgb(surface, 55, y) == TIMER_COLOR for y in range(80, 120))
        return right, left

    def test_timer_appears_late_and_sweeps_clockwise_to_full(self) -> None:
        limit = config.passenger_max_wait_time_ms
        self.assertEqual(self._timer_pixels(limit // 10), (0, 0))
        right, left = self._timer_pixels(limit // 2)
        self.assertGreater(right, 0, "half way: the right half is swept")
        self.assertEqual(left, 0, "half way: the left half is not yet")
        right, left = self._timer_pixels(limit)
        self.assertGreater(right, 0)
        self.assertGreater(left, 0, "overdue: the wedge is a full disc")

    def test_timer_is_a_neutral_grey_not_a_red_alarm(self) -> None:
        # The warning is grey on grey; colour belongs to the lines.
        station = Station(Circle(config.station_color, 30), Point(100, 100))
        passenger = Passenger(Circle(config.passenger_color, 5))
        passenger.wait_ms = config.passenger_max_wait_time_ms // 2
        station.add_passenger(passenger)
        surface = _canvas()
        station.draw(
            surface,
            current_time_ms=0,
            passenger_max_wait_time_ms=config.passenger_max_wait_time_ms,
            reduced_motion=True,
        )
        background = BACKGROUND[:3]
        # Swept half (right) and unswept track (left), both outside the station body.
        for x in (145, 55):
            pixel = _rgb(surface, x, 100)
            self.assertNotEqual(pixel, background, f"timer drawn at x={x}")
            self.assertLessEqual(
                max(pixel) - min(pixel), 24, f"timer pixel {pixel} at x={x} is not grey"
            )


class TestLinesAndPalette(unittest.TestCase):
    def test_display_color_maps_saturated_hues_and_keeps_greys(self) -> None:
        self.assertEqual(display_color((255, 0, 0)), LINE_PALETTE[0])
        self.assertEqual(display_color((0, 64, 255)), (47, 79, 168))
        self.assertEqual(display_color((180, 180, 180)), (180, 180, 180))
        for color in LINE_PALETTE:
            self.assertEqual(display_color(color), color)

    def test_open_lines_end_in_t_handles_and_loops_do_not(self) -> None:
        open_line = VisualPath(
            path_id="p",
            color=(255, 0, 0),
            order=0.0,
            is_looped=False,
            segments=(VisualSegment(0, "path", (100.0, 100.0), (300.0, 100.0)),),
        )
        renderer = NetworkRenderer()
        handles = terminal_handles(open_line, renderer.style)
        self.assertEqual(len(handles), 2)
        start_end, start_tip, bar_a, bar_b = handles[0]
        self.assertEqual(start_end, (100.0, 100.0))
        self.assertLess(start_tip[0], 100.0, "the stub continues outward")
        self.assertEqual(bar_a[0], bar_b[0], "the bar is perpendicular")
        looped = VisualPath("q", (255, 0, 0), 0.0, True, open_line.segments)
        self.assertEqual(terminal_handles(looped, renderer.style), ())

        surface = _canvas((400, 200))
        from rendering.network_renderer import _render_layouts_surface

        surface.blit(
            _render_layouts_surface((400, 200), (open_line,), renderer.style), (0, 0)
        )
        tip_x = round(start_tip[0])
        self.assertEqual(_rgb(surface, tip_x, 100 + 12), LINE_PALETTE[0])
        self.assertEqual(_rgb(surface, 200, 100 + 12), config.screen_color)

    def test_trains_are_line_coloured_with_white_riders(self) -> None:
        metro = Metro()
        metro.shape.color = (255, 0, 0)
        metro.position = Point(100, 100)
        metro.add_passenger(Passenger(Circle(config.passenger_color, 5)))
        surface = _canvas()
        metro.draw(surface)
        colors = {_rgb(surface, x, y) for x in range(72, 128) for y in range(87, 113)}
        self.assertIn(LINE_PALETTE[0], colors)
        self.assertIn(RIDER_COLOR, colors)
        self.assertNotIn(config.metro_outline_color, colors)

    def test_snap_blip_uses_the_drawn_line_palette(self) -> None:
        station = Station(Circle(config.station_color, 30), Point(100, 100))
        station.start_snap_blip(0, (255, 0, 0))
        surface = _canvas()
        station.draw_snap_blips(surface, config.station_snap_blip_duration_ms // 2)
        colors = {_rgb(surface, x, 100) for x in range(130, 170)}
        self.assertIn(LINE_PALETTE[0], colors)
        self.assertNotIn((255, 0, 0), colors)


class TestWaterRuns(unittest.TestCase):
    def test_clip_finds_the_in_water_run_and_skips_edge_runs(self) -> None:
        band = (100, 0, 200, 400)
        self.assertEqual(clip_to_band((0.0, 50.0), (300.0, 50.0), band), (1 / 3, 2 / 3))
        self.assertIsNone(clip_to_band((0.0, 50.0), (90.0, 50.0), band))
        self.assertIsNone(clip_to_band((100.0, 0.0), (100.0, 300.0), band))


class _Map:
    rivers = ((100, 0, 200, 400),)


def _lane(color, start, end) -> VisualPath:
    return VisualPath(
        "lane", color, 0.0, False, (VisualSegment(0, "path", start, end),)
    )


class TestWaterCrossingRaster(unittest.TestCase):
    def _water_surface(self) -> pygame.Surface:
        surface = _canvas((300, 400))
        pygame.draw.rect(surface, RIVER_COLOR, pygame.Rect(100, 0, 100, 400))
        return surface

    def test_adjacent_lanes_keep_both_lines_rails(self) -> None:
        red, blue = (255, 0, 0), (0, 64, 255)
        surface = self._water_surface()
        draw_crossings(
            surface,
            _Map(),
            (),
            (
                _lane(red, (0.0, 100.0), (300.0, 100.0)),
                _lane(blue, (0.0, 110.0), (300.0, 110.0)),
            ),
        )

        def count(color, y):
            return sum(_rgb(surface, x, y) == color for x in range(100, 200))

        self.assertGreater(count(display_color(red), 104), 0, "near rail survives")
        self.assertGreater(count(display_color(red), 96), 0)
        self.assertGreater(count(display_color(blue), 106), 0)
        self.assertGreater(count(display_color(blue), 114), 0)

    def test_diagonal_crossing_paints_nothing_on_dry_land(self) -> None:
        surface = self._water_surface()
        before = surface.copy()
        draw_crossings(
            surface, _Map(), (), (_lane((255, 0, 0), (0.0, 0.0), (300.0, 300.0)),)
        )
        for x in (*range(0, 100), *range(200, 300)):
            for y in range(0, 320):
                if surface.get_at((x, y)) != before.get_at((x, y)):
                    self.fail(f"dry-land pixel {(x, y)} changed")
        self.assertNotEqual(
            pygame.image.tobytes(surface, "RGBA"), pygame.image.tobytes(before, "RGBA")
        )
        self.assertEqual(surface.get_clip(), before.get_clip())


if __name__ == "__main__":
    unittest.main()
