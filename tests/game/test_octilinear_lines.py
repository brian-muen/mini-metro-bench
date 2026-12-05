"""Octilinear lines: entities, movement, crossings and replacement on bent hops."""

from __future__ import annotations

import math
import os
import sys
import unittest
from dataclasses import replace

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import entity.path as path_module
from config import (
    line_bend_setback,
    line_min_leg,
    path_order_shift,
    station_color,
    station_size,
)
from crossings import path_crossings, within_tunnel_budget
from entity.metro import Metro
from entity.passenger import Passenger
from entity.path import Path
from entity.path_segment import PathSegment
from entity.station import Station
from geometry.circle import Circle
from geometry.pentagon import Pentagon
from geometry.point import Point
from geometry.rect import Rect
from geometry.triangle import Triangle
from line_geometry import distance_from_start, lane_polyline, locate, polyline_length
from maps import CLASSIC
from mediator import Mediator
from path_replacement_geometry import validate_path_geometry

SHAPES = (
    lambda: Rect(station_color, 2 * station_size, 2 * station_size),
    lambda: Circle(station_color, station_size),
    lambda: Triangle(station_color, station_size),
    lambda: Pentagon(station_color, station_size),
)


def _stations(*positions: tuple[int, int]) -> list[Station]:
    return [
        Station(SHAPES[index % len(SHAPES)](), Point(*position))
        for index, position in enumerate(positions)
    ]


def _octilinear_path(stations: list[Station], loop: bool = False) -> Path:
    path = Path((10, 20, 30))
    path.line_geometry = "octilinear"
    for station in stations:
        path.add_station(station)
    if loop:
        path.set_loop()
    return path


def _off_polyline(segment, position: Point) -> float:
    points = [point.to_tuple() for point in segment.polyline]
    index, fraction = locate(points, position.to_tuple())
    a, b = points[index], points[index + 1]
    nearest = (a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction)
    return math.dist(nearest, position.to_tuple())


class TestPathSegmentShape(unittest.TestCase):
    def test_straight_segments_are_unchanged_single_chords(self):
        a, b = _stations((0, 0), (300, 100))
        segment = PathSegment((1, 2, 3), a, b, 2)
        self.assertEqual(segment.line_geometry, "straight")
        self.assertFalse(segment.is_bent)
        self.assertEqual(len(segment.polyline), 2)
        # Legacy lane: unit chord direction * 10, rotated 90 degrees and rounded to
        # (-3, 9), times the path order.
        self.assertEqual(segment.segment_start, Point(-6, 18))
        self.assertEqual(segment.segment_end, Point(294, 118))

    def test_octilinear_segment_polyline_is_the_canonical_lane(self):
        a, b = _stations((100, 300), (400, 100))
        segment = PathSegment((1, 2, 3), a, b, 1, "octilinear")
        expected = lane_polyline(
            (100, 300), (400, 100), path_order_shift, line_min_leg, line_bend_setback
        )
        self.assertTrue(segment.is_bent)
        self.assertEqual(tuple(p.to_tuple() for p in segment.polyline), expected)
        self.assertIs(segment.polyline[0], segment.segment_start)
        self.assertIs(segment.polyline[-1], segment.segment_end)

    def test_an_unknown_geometry_is_rejected_with_the_accepted_names(self):
        a, b = _stations((0, 0), (10, 10))
        with self.assertRaisesRegex(ValueError, "line_geometry 'wavy'.*octilinear"):
            PathSegment((1, 2, 3), a, b, 0, "wavy")

    def test_path_builds_its_segments_in_its_own_geometry(self):
        stations = _stations((100, 300), (400, 100), (400, 500))
        path = _octilinear_path(stations)
        self.assertTrue(
            all(s.line_geometry == "octilinear" for s in path.path_segments)
        )
        self.assertTrue(path.path_segments[0].is_bent)
        self.assertFalse(path.padding_segments[0].is_bent)
        straight = Path((1, 2, 3))
        for station in stations:
            straight.add_station(station)
        self.assertFalse(any(s.is_bent for s in straight.segments))


class TestMovementFollowsTheBend(unittest.TestCase):
    def _drive(self, stations, ticks, loop=False, dt=17):
        path = _octilinear_path(stations, loop)
        metro = Metro()
        path.add_metro(metro)
        trace = []
        for _ in range(ticks):
            path.move_metro(metro, dt)
            trace.append(
                (
                    metro.current_segment,
                    Point(metro.position.left, metro.position.top),
                    metro.is_forward,
                    metro.shape.degrees,
                )
            )
        return path, metro, trace

    def test_the_train_stays_on_the_drawn_polyline_for_the_whole_trip(self):
        stations = _stations((100, 300), (400, 100), (400, 500), (100, 520))
        _, _, trace = self._drive(stations, 1200)
        bent_seen = False
        for segment, position, _, _ in trace:
            if segment.is_bent:
                bent_seen = True
            self.assertLess(_off_polyline(segment, position), 1e-6)
        self.assertTrue(bent_seen)

    def test_compiled_coast_matches_the_python_for_the_whole_trip(self):
        kernel = path_module._lane_kernel
        if kernel is None:
            self.skipTest("lane kernel not built")
        stations = _stations((100, 300), (400, 100), (400, 500), (100, 520))
        accepted = []
        real = kernel.coast_bent

        def counting(*args):
            result = real(*args)
            accepted.append(bool(result))
            return result

        kernel.coast_bent = counting
        prepared = getattr(kernel, "coast_prepared", None)

        def counting_prepared(*args, **kwargs):
            result = prepared(*args, **kwargs)
            accepted.append(bool(result))
            return result

        if prepared is not None:
            kernel.coast_prepared = counting_prepared
        try:
            _, _, fast = self._drive_from_rest(stations, 400)
        finally:
            kernel.coast_bent = real
            if prepared is not None:
                kernel.coast_prepared = prepared
        self.assertIn(True, accepted)
        kernel.coast_bent = lambda *args: None
        if prepared is not None:
            kernel.coast_prepared = lambda *args, **kwargs: None
        try:
            _, _, plain = self._drive_from_rest(stations, 400)
        finally:
            kernel.coast_bent = real
            if prepared is not None:
                kernel.coast_prepared = prepared
        self.assertEqual(fast, plain)

    def _drive_from_rest(self, stations, ticks):
        path = _octilinear_path(stations)
        metro = Metro()
        path.add_metro(metro)
        metro.speed = 0
        trace = []
        for _ in range(ticks):
            path.move_metro(metro, 17, should_stop_at_next_station=lambda: True)
            trace.append(
                (
                    round(metro.position.left, 9),
                    round(metro.position.top, 9),
                    round(metro.speed, 12),
                    metro.is_forward,
                    round(metro.shape.degrees, 9),
                    metro.current_station,
                )
            )
        return path, metro, trace

    def test_a_bent_hop_reuses_its_lane_until_a_vertex_moves(self):
        stations = _stations((100, 300), (400, 100))
        path = _octilinear_path(stations)
        metro = Metro()
        path.add_metro(metro)
        path.move_metro(metro, 17)
        calls = []
        real = path_module._point_tuples

        def spy(polyline):
            calls.append(polyline)
            return real(polyline)

        path_module._point_tuples = spy
        try:
            path.move_metro(metro, 17)
            self.assertEqual(calls, [])
            metro.current_segment.polyline[1].left += 40
            path.move_metro(metro, 17)
            self.assertEqual(len(calls), 1)
        finally:
            path_module._point_tuples = real

    def test_a_cached_coast_does_not_reread_vertices_in_python(self):
        kernel = path_module._lane_kernel
        if kernel is None or getattr(kernel, "coast_prepared", None) is None:
            self.skipTest("lane kernel not built")
        stations = _stations((100, 300), (400, 100))
        path = _octilinear_path(stations)
        metro = Metro()
        path.add_metro(metro)
        path.move_metro(metro, 17)
        calls = []
        real = path_module._coordinates_match

        def spy(polyline, cached):
            calls.append(polyline)
            return real(polyline, cached)

        path_module._coordinates_match = spy
        try:
            path.move_metro(metro, 17)
            self.assertEqual(calls, [])
            metro.current_segment.polyline[1].left += 40
            path.move_metro(metro, 17)
            self.assertEqual(len(calls), 1)
        finally:
            path_module._coordinates_match = real

    def test_the_train_covers_the_polyline_length_not_the_chord(self):
        stations = _stations((100, 300), (400, 100))
        path = _octilinear_path(stations)
        metro = Metro()
        path.add_metro(metro)
        segment = path.path_segments[0]
        length = polyline_length([p.to_tuple() for p in segment.polyline])
        chord = math.dist((100, 300), (400, 100))
        self.assertGreater(length, chord + 5)
        travelled, steps = 0.0, 0
        previous = distance_from_start(
            [p.to_tuple() for p in segment.polyline], metro.position.to_tuple()
        )
        while metro.current_station is not path.stations[1] and steps < 5000:
            path.move_metro(metro, 17)
            now = distance_from_start(
                [p.to_tuple() for p in segment.polyline], metro.position.to_tuple()
            )
            travelled += now - previous
            previous = now
            steps += 1
        self.assertIs(metro.current_station, path.stations[1])
        self.assertAlmostEqual(travelled, length, places=6)
        self.assertEqual(metro.position, segment.segment_end)

    def test_travel_time_matches_speed_over_the_polyline(self):
        stations = _stations((100, 300), (400, 100))
        path = _octilinear_path(stations)
        metro = Metro()
        path.add_metro(metro)
        length = polyline_length([p.to_tuple() for p in path.path_segments[0].polyline])
        elapsed = 0
        while metro.current_station is None and elapsed < 100_000:
            path.move_metro(metro, 10)
            elapsed += 10
        # Constant max speed over the polyline (no stopping at the end here).
        self.assertAlmostEqual(
            elapsed * metro.max_speed, length, delta=2 * 10 * metro.max_speed
        )

    def test_heading_follows_each_leg_of_the_bend(self):
        stations = _stations((100, 300), (400, 100))
        path = _octilinear_path(stations)
        metro = Metro()
        path.add_metro(metro)
        headings = set()
        while metro.current_station is None:
            path.move_metro(metro, 17)
            headings.add(round(metro.shape.degrees, 6))
        # Starts along the horizontal leg (0 degrees) and ends on the 45 degree leg
        # heading up the screen (-45 degrees); the fillet sweeps in between.
        self.assertIn(0.0, headings)
        self.assertIn(-45.0, headings)
        self.assertTrue(any(-45.0 < h < 0.0 for h in headings))

    def test_the_train_reverses_back_along_the_same_bend(self):
        stations = _stations((100, 300), (400, 100))
        path, metro, trace = self._drive(stations, 1500)
        self.assertIn(False, {forward for _, _, forward, _ in trace})
        for segment, position, _, _ in trace:
            self.assertLess(_off_polyline(segment, position), 1e-6)

    def test_looped_octilinear_line_keeps_the_train_on_every_hop(self):
        stations = _stations((100, 300), (500, 120), (520, 520))
        _, _, trace = self._drive(stations, 2500, loop=True)
        for segment, position, _, _ in trace:
            self.assertLess(_off_polyline(segment, position), 1e-6)

    def test_extending_a_line_keeps_a_mid_bend_train_in_place(self):
        stations = _stations((100, 300), (400, 100), (400, 500))
        path = _octilinear_path(stations[:2])
        metro = Metro()
        path.add_metro(metro)
        for _ in range(60):
            path.move_metro(metro, 17)
        before = Point(metro.position.left, metro.position.top)
        progress = path.path_segments[0].progress_of(before)
        path.add_station(stations[2])
        self.assertTrue(
            metro.current_segment is path.segments[metro.current_segment_idx]
        )
        self.assertAlmostEqual(
            path.path_segments[0].progress_of(metro.position), progress, places=9
        )
        self.assertLess(_off_polyline(metro.current_segment, metro.position), 1e-6)
        self.assertAlmostEqual(
            math.dist(before.to_tuple(), metro.position.to_tuple()), 0, places=6
        )

    def test_straight_geometry_still_moves_along_the_single_chord(self):
        stations = _stations((100, 300), (400, 100))
        path = Path((10, 20, 30))
        for station in stations:
            path.add_station(station)
        metro = Metro()
        path.add_metro(metro)
        for _ in range(40):
            path.move_metro(metro, 17)
            self.assertAlmostEqual(
                _off_polyline(path.segments[0], metro.position), 0, places=9
            )


class TestShippedConfigKeepsLanesFromFolding(unittest.TestCase):
    def test_min_leg_exceeds_the_mitre_shortening_of_the_widest_lane(self):
        from config import num_paths

        widest = path_order_shift * (num_paths - 1)  # logical lanes, uncentred
        self.assertGreater(line_min_leg, math.tan(math.pi / 8) * widest)

    def test_the_widest_lane_of_a_just_long_enough_leg_does_not_fold_back(self):
        from config import num_paths

        widest = path_order_shift * (num_paths - 1)
        # Shortest bent hop the rule allows: both legs exactly min_leg long.
        a = (0.0, 0.0)
        b = (line_min_leg * (1 + math.sqrt(0.5)), line_min_leg * math.sqrt(0.5))
        for shift in (-widest, widest):
            lane = lane_polyline(a, b, shift, line_min_leg, line_bend_setback)
            for first, second in zip(lane, lane[1:]):
                # Never runs backwards against the hop's left-to-right direction.
                self.assertGreaterEqual(second[0] - first[0], -1e-9)


class TestCrossingsUseTheLegs(unittest.TestCase):
    S, E = Point(0, 0), Point(100, 40)  # legs: (0,0)-(60,0), (60,0)-(100,40)

    def test_a_band_only_the_chord_crosses_costs_no_tunnel_octilinear(self):
        band = (20.0, 10.0, 40.0, 30.0)
        self.assertEqual(len(path_crossings([self.S, self.E], False, (band,))), 1)
        self.assertEqual(
            len(path_crossings([self.S, self.E], False, (band,), "octilinear")), 0
        )

    def test_a_band_only_the_diagonal_leg_crosses_costs_a_tunnel_octilinear(self):
        band = (70.0, 0.0, 90.0, 20.0)
        self.assertEqual(len(path_crossings([self.S, self.E], False, (band,))), 0)
        crossings = path_crossings([self.S, self.E], False, (band,), "octilinear")
        self.assertEqual(len(crossings), 1)
        self.assertEqual(crossings[0], Point(70, 10))

    def test_a_bend_inside_a_band_is_one_crossing_not_two(self):
        band = (50.0, -10.0, 70.0, 10.0)
        crossings = path_crossings([self.S, self.E], False, (band,), "octilinear")
        self.assertEqual(len(crossings), 1)
        self.assertEqual(crossings[0], Point(50, 0))

    def test_a_bend_exactly_on_a_band_edge_is_still_one_crossing(self):
        # Corner (60, 0): on the band's left edge (entering) and on its right edge
        # (leaving) -- neither double counts nor drops the traverse.
        entering = (60.0, -10.0, 80.0, 20.0)
        leaving = (40.0, -10.0, 60.0, 20.0)
        for band in (entering, leaving):
            with self.subTest(band=band):
                crossings = path_crossings(
                    [self.S, self.E], False, (band,), "octilinear"
                )
                self.assertEqual(len(crossings), 1)

    def test_a_bend_touching_a_band_corner_from_outside_is_free(self):
        # The corner (60, 0) grazes the band's corner; no interior is crossed.
        band = (60.0, -20.0, 80.0, 0.0)
        self.assertEqual(
            path_crossings([self.S, self.E], False, (band,), "octilinear"), ()
        )

    def test_both_legs_crossing_one_wide_band_is_one_crossing(self):
        # Horizontal leg enters, diagonal leg leaves: a single traverse.
        band = (40.0, -10.0, 80.0, 20.0)
        crossings = path_crossings([self.S, self.E], False, (band,), "octilinear")
        self.assertEqual(len(crossings), 1)

    def test_a_lake_between_two_legs_can_be_crossed_twice(self):
        # A hop that leaves the band after leg one and re-enters on leg two crosses
        # it twice: legs (0,0)-(60,0) and (60,0)-(100,40) around a band at the bend
        # that the first leg only clips and the second passes through.
        band = (20.0, -5.0, 30.0, 5.0)  # clipped by leg one only
        other = (80.0, 10.0, 90.0, 30.0)  # crossed by leg two only
        crossings = path_crossings([self.S, self.E], False, (band, other), "octilinear")
        self.assertEqual(len(crossings), 2)

    def test_loop_closure_uses_its_own_legs(self):
        positions = [Point(0, 0), Point(100, 40), Point(100, 140)]
        band = (-10.0, 60.0, 40.0, 120.0)
        straight = path_crossings(positions, True, (band,))
        octilinear = path_crossings(positions, True, (band,), "octilinear")
        # Closing hop (100,140)->(0,0): the chord passes right of the band (x > 43
        # inside it), but the octilinear route drops down x=0 from the leftmost
        # station and then cuts the diagonal through the band's corner.
        self.assertEqual(len(straight), 0)
        self.assertEqual(len(octilinear), 1)
        # Entry is on the way back from (100, 140): the band's right edge.
        self.assertEqual(octilinear[0], Point(40, 80))

    def test_the_tunnel_budget_gate_counts_the_legs_the_host_draws(self):
        class Host:
            paths: list = []

            def __init__(self, geometry, budget):
                self.map_definition = replace(_one_river_map(), tunnel_budget=budget)
                self.line_geometry = geometry

        stations = _stations((0, 0), (100, 40))
        self.assertFalse(within_tunnel_budget(Host("straight", 0), stations, False))
        self.assertTrue(within_tunnel_budget(Host("octilinear", 0), stations, False))

    def test_mediator_tunnels_consumed_use_the_path_geometry(self):
        mediator = Mediator(seed=1, map_definition=_one_river_map())
        stations = _stations((0, 0), (100, 40))
        for geometry, expected in (("octilinear", 0), ("straight", 1)):
            path = Path((1, 2, 3))
            path.line_geometry = geometry
            for station in stations:
                path.add_station(station)
            mediator.paths = [path]
            self.assertEqual(mediator.consumed_tunnels, expected, geometry)


def _one_river_map():
    return replace(
        CLASSIC, map_id="t", rivers=((20.0, 10.0, 40.0, 30.0),), tunnel_budget=3
    )


def _octilinear_mediator(positions, seed=7):
    mediator = Mediator(seed=seed)
    mediator.line_geometry = "octilinear"
    stations = _stations(*positions)
    mediator.all_stations = stations
    mediator.stations = stations
    mediator.paths = []
    mediator.metros = []
    mediator.passengers = []
    mediator.travel_plans = {}
    mediator.unlocked_num_paths = mediator.num_paths
    mediator.station_spawn_interval_steps = {s: 10**9 for s in stations}
    mediator.station_steps_since_last_spawn = {s: 0 for s in stations}
    return mediator, stations


class TestMediatorOwnsTheSwitch(unittest.TestCase):
    def test_new_games_are_octilinear_and_lines_inherit_it(self):
        mediator = Mediator(seed=2)
        self.assertEqual(mediator.line_geometry, "octilinear")
        mediator, _ = _octilinear_mediator(
            [(100, 300), (400, 100), (400, 500), (700, 300)]
        )
        path = mediator.create_path_from_station_indices([0, 1, 2])
        self.assertEqual(path.line_geometry, "octilinear")
        self.assertTrue(path.path_segments[0].is_bent)

    def test_an_unknown_value_is_rejected_with_the_accepted_names(self):
        with self.assertRaisesRegex(ValueError, "line_geometry 'round'.*straight"):
            Mediator(seed=2).line_geometry = "round"

    def test_switching_rebuilds_lines_without_moving_the_trains(self):
        mediator, _ = _octilinear_mediator([(100, 300), (400, 100), (400, 500)])
        path = mediator.create_path_from_station_indices([0, 1, 2])
        mediator.assign_locomotive(path)
        for _ in range(40):
            mediator.increment_time(17)
        metro = mediator.metros[0]
        before = metro.position.to_tuple()
        mediator.line_geometry = "straight"
        self.assertEqual(path.line_geometry, "straight")
        self.assertFalse(any(s.is_bent for s in path.segments))
        self.assertLess(_off_polyline(metro.current_segment, metro.position), 1e-6)
        self.assertLess(math.dist(before, metro.position.to_tuple()), 400)

    def test_replace_path_validates_and_keeps_a_train_mid_bend(self):
        mediator, stations = _octilinear_mediator(
            [(100, 300), (400, 100), (400, 500), (700, 300)]
        )
        first = mediator.create_path_from_station_indices([0, 1])
        second = mediator.create_path_from_station_indices([1, 2])
        self.assertIsNotNone(second)
        mediator.assign_locomotive(first)
        for _ in range(45):
            mediator.increment_time(17)
        metro = mediator.metros[0]
        self.assertTrue(metro.current_segment.is_bent)
        position = metro.position.to_tuple()
        self.assertTrue(mediator.replace_path(first, [0, 1, 3]))
        self.assertEqual(metro.position.to_tuple(), position)
        self.assertTrue(
            metro.current_segment is first.segments[metro.current_segment_idx]
        )
        self.assertLess(_off_polyline(metro.current_segment, metro.position), 1e-6)
        for path in mediator.paths:
            self.assertTrue(
                validate_path_geometry(
                    path,
                    path.stations,
                    path.is_looped,
                    lane_spacing=path_order_shift,
                    stroke_width=10,
                )
            )
        for _ in range(900):
            mediator.increment_time(17)
            self.assertLess(_off_polyline(metro.current_segment, metro.position), 1e-6)

    def test_validation_rejects_a_polyline_that_is_not_the_canonical_lane(self):
        mediator, _ = _octilinear_mediator([(100, 300), (400, 100)])
        path = mediator.create_path_from_station_indices([0, 1])
        style = dict(lane_spacing=path_order_shift, stroke_width=10)
        self.assertTrue(validate_path_geometry(path, path.stations, False, **style))
        segment = path.path_segments[0]
        segment._polyline = (segment.segment_start, segment.segment_end)
        self.assertFalse(validate_path_geometry(path, path.stations, False, **style))

    def test_a_passenger_still_rides_a_bent_line_to_their_destination(self):
        mediator, stations = _octilinear_mediator([(100, 300), (400, 100), (400, 500)])
        path = mediator.create_path_from_station_indices([0, 1])
        mediator.assign_locomotive(path)
        passenger = Passenger(stations[1].shape)
        stations[0].add_passenger(passenger)
        mediator.passengers.append(passenger)
        for _ in range(900):
            mediator.increment_time(17)
        self.assertEqual(mediator.deliveries, 1)


if __name__ == "__main__":
    unittest.main()
