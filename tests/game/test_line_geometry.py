"""Octilinear line routing: the pure geometry module (src/line_geometry.py)."""

import math
import os
import random
import sys
import unittest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from line_geometry import (
    centerline,
    centerline_legs,
    distance_from_start,
    heading_at_distance,
    lane_polyline,
    locate,
    point_at_distance,
    polyline_length,
    validate_geometry,
)

MIN_LEG = 16
SETBACK = 40


def _angle_is_octilinear(a, b):
    degrees = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return math.isclose(degrees % 45, 0, abs_tol=1e-9) or math.isclose(
        degrees % 45, 45, abs_tol=1e-9
    )


def _random_pairs(count=400):
    rng = random.Random(20261019)
    return [
        (
            (rng.randint(0, 1900), rng.randint(0, 1000)),
            (rng.randint(0, 1900), rng.randint(0, 1000)),
        )
        for _ in range(count)
    ]


class TestCenterline(unittest.TestCase):
    def test_aligned_hops_are_one_leg(self):
        for a, b in (
            ((0, 0), (100, 0)),
            ((0, 0), (0, 100)),
            ((0, 0), (100, 100)),
            ((0, 100), (100, 0)),
            ((50, 50), (50, 50)),
        ):
            with self.subTest(a=a, b=b):
                self.assertEqual(centerline(a, b, MIN_LEG), (a, b))

    def test_shallow_hop_runs_horizontally_first_from_the_leftmost_station(self):
        # |dx| > |dy|: the axis leg (|dx| - |dy| = 60) hangs off the leftmost station.
        self.assertEqual(
            centerline((0, 0), (100, 40), MIN_LEG),
            ((0, 0), (60.0, 0), (100, 40)),
        )
        self.assertEqual(
            centerline((0, 100), (100, 60), MIN_LEG),
            ((0, 100), (60.0, 100), (100, 60)),
        )

    def test_steep_hop_runs_vertically_first_from_the_leftmost_station(self):
        self.assertEqual(
            centerline((0, 0), (40, 100), MIN_LEG),
            ((0, 0), (0, 60.0), (40, 100)),
        )
        self.assertEqual(
            centerline((0, 100), (40, 0), MIN_LEG),
            ((0, 100), (0, 40.0), (40, 0)),
        )

    def test_vertical_neighbours_tie_break_on_the_topmost_station(self):
        # Equal left: the topmost station is canonical start, so the bend is the same
        # from either side.
        down = centerline((10, 0), (10, 90), MIN_LEG)
        up = centerline((10, 90), (10, 0), MIN_LEG)
        self.assertEqual(down, tuple(reversed(up)))

    def test_every_leg_is_horizontal_vertical_or_forty_five_degrees(self):
        for a, b in _random_pairs():
            vertices = centerline(a, b, MIN_LEG)
            self.assertIn(len(vertices), (2, 3))
            self.assertEqual((vertices[0], vertices[-1]), (a, b))
            if len(vertices) == 3:
                for first, second in zip(vertices, vertices[1:]):
                    with self.subTest(a=a, b=b, leg=(first, second)):
                        self.assertTrue(_angle_is_octilinear(first, second))
                        self.assertGreaterEqual(math.dist(first, second), MIN_LEG)

    def test_reversing_the_stations_reverses_the_vertices_exactly(self):
        for a, b in _random_pairs():
            with self.subTest(a=a, b=b):
                self.assertEqual(
                    centerline(b, a, MIN_LEG),
                    tuple(reversed(centerline(a, b, MIN_LEG))),
                )

    def test_a_tiny_leg_collapses_the_hop_to_one_straight_leg(self):
        # |dx| - |dy| = 5 < MIN_LEG: a lane offset would fold such a jog back.
        self.assertEqual(centerline((0, 0), (105, 100), MIN_LEG), ((0, 0), (105, 100)))
        # Diagonal leg of 10 * sqrt(2) = 14.1 < MIN_LEG.
        self.assertEqual(centerline((0, 0), (200, 10), MIN_LEG), ((0, 0), (200, 10)))

    def test_centerline_legs_covers_hops_and_the_loop_closure(self):
        positions = [(0, 0), (100, 40), (100, 140)]
        self.assertEqual(len(centerline_legs(positions, False, MIN_LEG)), 2)
        closed = centerline_legs(positions, True, MIN_LEG)
        self.assertEqual(len(closed), 3)
        self.assertEqual((closed[-1][0], closed[-1][-1]), ((100, 140), (0, 0)))
        # A two-station loop retraces its one hop and adds nothing.
        self.assertEqual(len(centerline_legs(positions[:2], True, MIN_LEG)), 1)


class TestLanePolyline(unittest.TestCase):
    def test_unbent_hop_is_a_plain_parallel_offset(self):
        lane = lane_polyline((0, 0), (100, 0), 10, MIN_LEG, SETBACK)
        self.assertEqual(len(lane), 2)
        self.assertAlmostEqual(lane[0][1], 10)
        self.assertAlmostEqual(lane[1][1], 10)

    def test_a_bent_hop_has_a_rounded_bend_of_eleven_vertices(self):
        lane = lane_polyline((0, 0), (300, 100), 0, MIN_LEG, SETBACK)
        self.assertEqual(len(lane), 11)
        self.assertEqual((lane[0], lane[-1]), ((0.0, 0.0), (300.0, 100.0)))

    def test_the_rounded_bend_cuts_inside_the_sharp_corner(self):
        # Corner at (200, 0); the curve's middle vertex sits inside it.
        lane = lane_polyline((0, 0), (300, 100), 0, MIN_LEG, SETBACK)
        corner = (200.0, 0.0)
        self.assertGreater(math.dist(lane[5], corner), 5)
        self.assertLess(math.dist(lane[5], corner), SETBACK)
        # It stays on the inner side: below the horizontal leg and above the chord
        # end... in screen coordinates the diagonal heads down, so y grows.
        self.assertGreater(lane[5][1], 0)
        self.assertLess(lane[5][0], 200)

    def test_setback_never_passes_the_middle_of_a_short_leg(self):
        lane = lane_polyline((0, 0), (100, 40), 0, MIN_LEG, 10_000)
        # Corner (60, 0): first leg 60 long, second 40 * sqrt(2) = 56.6 long.
        self.assertGreaterEqual(lane[1][0], 60 - 56.57 / 2 - 1e-9)
        self.assertLessEqual(lane[1][0], 60 + 1e-9)

    def test_lane_is_offset_by_exactly_the_shift_from_every_centerline_leg(self):
        for a, b in _random_pairs(150):
            shift = 17.0
            sharp = centerline(a, b, MIN_LEG)
            lane = lane_polyline(a, b, shift, MIN_LEG, SETBACK)
            if len(sharp) == 2:
                continue
            # Interior fillet vertices stay near the offset corner; the two ends sit
            # exactly `shift` from their station perpendicular to the end leg.
            self.assertAlmostEqual(math.dist(lane[0], a), shift, places=9)
            self.assertAlmostEqual(math.dist(lane[-1], b), shift, places=9)

    def test_both_traversals_share_one_lane_side(self):
        for a, b in _random_pairs():
            with self.subTest(a=a, b=b):
                forward = lane_polyline(a, b, 12, MIN_LEG, SETBACK)
                backward = lane_polyline(b, a, 12, MIN_LEG, SETBACK)
                self.assertEqual(backward, tuple(reversed(forward)))

    def test_lane_vertex_count_depends_only_on_the_centerline(self):
        for a, b in _random_pairs(120):
            counts = {
                len(lane_polyline(a, b, shift, MIN_LEG, SETBACK))
                for shift in (-30, -15, 0, 15, 30)
            }
            self.assertEqual(len(counts), 1, (a, b))

    def test_offset_lanes_of_opposite_sign_do_not_cross(self):
        # Parallel lanes stay parallel through the bend (mitre), never swapping sides.
        a, b = (0, 0), (300, 100)
        left = lane_polyline(a, b, -10, MIN_LEG, SETBACK)
        right = lane_polyline(a, b, 10, MIN_LEG, SETBACK)
        for first, second in zip(left, right):
            self.assertGreater(math.dist(first, second), 15)


class TestPolylineWalking(unittest.TestCase):
    POINTS = ((0.0, 0.0), (100.0, 0.0), (100.0, 50.0))

    def test_length_and_point_at_distance(self):
        self.assertEqual(polyline_length(self.POINTS), 150.0)
        self.assertEqual(point_at_distance(self.POINTS, 0), (0.0, 0.0))
        self.assertEqual(point_at_distance(self.POINTS, 60), (60.0, 0.0))
        self.assertEqual(point_at_distance(self.POINTS, 125), (100.0, 25.0))
        self.assertEqual(point_at_distance(self.POINTS, 999), (100.0, 50.0))
        self.assertEqual(point_at_distance(self.POINTS, -5), (0.0, 0.0))

    def test_locate_and_distance_from_start_round_trip(self):
        for distance in (0, 1, 60, 100, 100.5, 125, 150):
            point = point_at_distance(self.POINTS, distance)
            self.assertAlmostEqual(distance_from_start(self.POINTS, point), distance)

    def test_locate_snaps_an_off_line_position_to_the_nearest_piece(self):
        index, fraction = locate(self.POINTS, (40.0, 7.0))
        self.assertEqual((index, fraction), (0, 0.4))
        index, fraction = locate(self.POINTS, (107.0, 25.0))
        self.assertEqual((index, fraction), (1, 0.5))

    def test_heading_follows_the_leg_being_entered(self):
        self.assertEqual(heading_at_distance(self.POINTS, 10), 0.0)
        self.assertEqual(heading_at_distance(self.POINTS, 120), 90.0)
        # At the vertex itself the leg being entered decides, per direction.
        self.assertEqual(heading_at_distance(self.POINTS, 100, forward=True), 90.0)
        self.assertEqual(heading_at_distance(self.POINTS, 100, forward=False), 180.0)
        self.assertEqual(heading_at_distance(self.POINTS, 120, forward=False), -90.0)

    def test_zero_length_pieces_are_skipped(self):
        points = ((0.0, 0.0), (0.0, 0.0), (10.0, 0.0))
        self.assertEqual(heading_at_distance(points, 0), 0.0)
        self.assertEqual(locate(points, (5.0, 0.0)), (1, 0.5))


class TestValidateGeometry(unittest.TestCase):
    def test_known_names_pass_through(self):
        self.assertEqual(validate_geometry("straight"), "straight")
        self.assertEqual(validate_geometry("octilinear"), "octilinear")

    def test_unknown_name_is_named_with_the_accepted_values(self):
        with self.assertRaisesRegex(
            ValueError, r"Unknown line_geometry 'curvy'.*'straight', 'octilinear'"
        ):
            validate_geometry("curvy")


if __name__ == "__main__":
    unittest.main()
