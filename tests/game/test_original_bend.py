"""Rounded bends for ``line_geometry == "original"`` (mm-current-8).

Geometry units scale by 30/36 to screen pixels: a 24-unit
corner radius is 20 px, a lane step of 12 is 10 px, and the full-radius lateral
offset of 22.173107 is 18.477589 px.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from original_bend import (
    ARC_SEGMENTS,
    CORNER_RADIUS,
    FULL_RADIUS_LATERAL,
    original_lane_polyline,
)

TOLERANCE = 1e-9


def _circle_through(points):
    """Centre and radius of the circle through three points."""

    (ax, ay), (bx, by), (cx, cy) = points
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    ux = (
        (ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by)
    ) / d
    uy = (
        (ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax)
    ) / d
    return (ux, uy), math.dist((ux, uy), (ax, ay))


def _arc(polyline):
    """The arc vertices: everything between the two station ends."""

    return polyline[1:-1]


class OriginalBendShapeTest(unittest.TestCase):
    def test_the_game_constants_in_simulator_units(self):
        self.assertAlmostEqual(CORNER_RADIUS, 24 * 30 / 36)
        self.assertAlmostEqual(FULL_RADIUS_LATERAL, 22.173107 * 30 / 36, places=5)
        self.assertEqual(ARC_SEGMENTS, 4)

    def test_a_bend_is_a_circular_arc_of_the_corner_radius(self):
        line = original_lane_polyline((0.0, 0.0), (200.0, 100.0), 0.0)
        arc = _arc(line)
        self.assertEqual(len(arc), ARC_SEGMENTS + 1)
        centre, radius = _circle_through((arc[0], arc[2], arc[-1]))
        self.assertAlmostEqual(radius, CORNER_RADIUS)
        for point in arc:
            self.assertAlmostEqual(math.dist(point, centre), CORNER_RADIUS)

    def test_the_arc_is_tangent_to_both_legs(self):
        # Shallow hop: horizontal from the left station, then 45 degrees.
        line = original_lane_polyline((0.0, 0.0), (200.0, 100.0), 0.0)
        arc = _arc(line)
        self.assertAlmostEqual(arc[0][1], 0.0)  # still on the horizontal leg
        tangent = CORNER_RADIUS * math.tan(math.pi / 8)
        self.assertAlmostEqual(arc[0][0], 100.0 - tangent)
        end_dx, end_dy = arc[-1][0] - 100.0, arc[-1][1]
        self.assertAlmostEqual(end_dx, end_dy)  # on the diagonal leg
        self.assertAlmostEqual(math.hypot(end_dx, end_dy), tangent)

    def test_parallel_lanes_bend_concentrically_a_lane_step_apart(self):
        a, b = (0.0, 0.0), (200.0, 100.0)
        centres, radii = [], []
        for shift in (-10.0, 0.0, 10.0):
            arc = _arc(original_lane_polyline(a, b, shift))
            centre, radius = _circle_through((arc[0], arc[2], arc[-1]))
            centres.append(centre)
            radii.append(radius)
        for centre in centres[1:]:
            self.assertAlmostEqual(centre[0], centres[0][0])
            self.assertAlmostEqual(centre[1], centres[0][1])
        self.assertEqual(sorted(round(r, 9) for r in radii), [10.0, 20.0, 30.0])

    def test_a_small_lateral_offset_shrinks_the_radius_in_proportion(self):
        lateral = 9.0
        line = original_lane_polyline((0.0, 0.0), (200.0, lateral), 0.0)
        _centre, radius = _circle_through((line[1], line[3], line[-2]))
        self.assertAlmostEqual(radius, CORNER_RADIUS * lateral / FULL_RADIUS_LATERAL)

    def test_a_radius_of_one_game_unit_or_less_is_a_sharp_corner(self):
        lateral = FULL_RADIUS_LATERAL / 24 * 0.9  # radius 0.9 game units
        line = original_lane_polyline((0.0, 0.0), (200.0, lateral), 0.0)
        self.assertEqual(len(line), 3)
        self.assertAlmostEqual(line[1][0], 200.0 - lateral)
        self.assertAlmostEqual(line[1][1], 0.0)

    def test_a_short_leg_still_bends_where_octilinear_went_straight(self):
        # A 14 px diagonal leg is under line_min_leg (16): "octilinear" drew this
        # hop as one straight chord.
        line = original_lane_polyline((0.0, 0.0), (200.0, 10.0), 0.0)
        self.assertGreater(len(line), 2)
        self.assertAlmostEqual(line[0][1], 0.0)
        self.assertAlmostEqual(line[-1][1], 10.0)

    def test_aligned_hops_have_no_bend(self):
        for end in ((100.0, 0.0), (0.0, 100.0), (100.0, 100.0), (-70.0, 70.0)):
            with self.subTest(end):
                line = original_lane_polyline((0.0, 0.0), end, 0.0)
                self.assertEqual(line, ((0.0, 0.0), end))

    def test_reversed_hops_retrace_the_same_lane(self):
        a, b = (10.0, 20.0), (250.0, 90.0)
        for shift in (-10.0, 0.0, 10.0):
            with self.subTest(shift):
                forward = original_lane_polyline(a, b, shift)
                backward = original_lane_polyline(b, a, shift)
                self.assertEqual(forward, tuple(reversed(backward)))

    def test_lane_ends_sit_beside_the_stations_like_octilinear(self):
        line = original_lane_polyline((0.0, 0.0), (200.0, 100.0), 10.0)
        self.assertAlmostEqual(line[0][0], 0.0)
        self.assertAlmostEqual(abs(line[0][1]), 10.0)

    def test_every_lane_moves_forward_without_doubling_back(self):
        # Short legs and inner lanes: the drive must never reverse along a hop.
        cases = [
            ((0.0, 0.0), (40.0, 30.0)),
            ((0.0, 0.0), (30.0, 40.0)),
            ((0.0, 0.0), (200.0, 195.0)),
            ((0.0, 0.0), (20.0, 3.0)),
            ((5.0, 5.0), (-60.0, 20.0)),
        ]
        for a, b in cases:
            for shift in (-20.0, -10.0, 0.0, 10.0, 20.0):
                with self.subTest(a=a, b=b, shift=shift):
                    line = original_lane_polyline(a, b, shift)
                    chord = (b[0] - a[0], b[1] - a[1])
                    for p, q in zip(line, line[1:]):
                        step = (q[0] - p[0], q[1] - p[1])
                        self.assertGreater(math.hypot(*step), TOLERANCE)
                        self.assertGreater(
                            step[0] * chord[0] + step[1] * chord[1], -TOLERANCE
                        )


if __name__ == "__main__":
    unittest.main()
