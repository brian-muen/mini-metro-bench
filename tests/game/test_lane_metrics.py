"""``LaneMetrics`` answers bit-for-bit what the ``line_geometry`` functions answer.

Metros drive bent lanes through the cached metrics, so any float difference
would change positions and every later state digest. Equality here is exact
``==`` on floats plus a ``repr`` check, which also separates ``0.0`` from
``-0.0`` and ``200`` from ``200.0``.
"""

import math
import os
import random
import sys
import unittest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from config import line_bend_setback, line_min_leg
from line_geometry import (
    LaneMetrics,
    distance_from_start,
    heading_at_distance,
    lane_metrics,
    lane_polyline,
    locate,
    point_at_distance,
    polyline_length,
)


def _lanes(rng):
    for _ in range(400):
        a = (rng.uniform(0, 1900), rng.uniform(0, 1100))
        b = (rng.uniform(0, 1900), rng.uniform(0, 1100))
        shift = rng.choice((0.0, 8.0, -8.0, 16.0, -24.0))
        yield tuple(lane_polyline(a, b, shift, line_min_leg, line_bend_setback))
    yield ((0, 0), (100, 0), (100, 0), (200, 100))
    yield ((0.0, -0.0), (-0.0, 50.0), (30.0, 80.0))
    yield ((-0.0, 0.0), (0.0, 50.0), (30.0, 80.0))
    yield ((5, 5), (5, 5), (5, 5))
    yield ((200, 0), (200, 0.0), (300, 0))


def _probes(rng, points, total):
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    for point in points:
        yield point
    for _ in range(30):
        yield (
            rng.uniform(min(xs) - 40, max(xs) + 40),
            rng.uniform(min(ys) - 40, max(ys) + 40),
        )
    for distance in (0.0, -0.0, total, total + 1.0):
        yield point_at_distance(points, distance)


def _same(test, left, right, context):
    test.assertEqual(repr(left), repr(right), context)


class LaneMetricsTest(unittest.TestCase):
    def test_metrics_match_the_module_functions_exactly(self):
        rng = random.Random(20261024)
        checked = 0
        for points in _lanes(rng):
            metrics = LaneMetrics(points)
            total = polyline_length(points)
            _same(self, metrics.total, total, points)
            for position in _probes(rng, points, total):
                context = (points, position)
                _same(self, metrics.locate(position), locate(points, position), context)
                if len(points) >= 2:
                    _same(
                        self,
                        metrics.distance_from_start(position),
                        distance_from_start(points, position),
                        context,
                    )
            distances = [rng.uniform(-10, total + 10) for _ in range(30)]
            distances += [0.0, -0.0, total, total + 1e-9]
            distances += [polyline_length(points[: i + 1]) for i in range(len(points))]
            for distance in distances:
                context = (points, distance)
                _same(
                    self,
                    metrics.point_at_distance(points, distance),
                    point_at_distance(points, distance),
                    context,
                )
                for forward in (True, False):
                    _same(
                        self,
                        metrics.heading_at_distance(points, distance, forward),
                        heading_at_distance(points, distance, forward),
                        (points, distance, forward),
                    )
            checked += 1
        self.assertGreater(checked, 400)

    def test_shared_cache_entries_keep_the_callers_coordinates(self):
        ints = ((200, 0), (300, 0), (300, 100))
        floats = ((200.0, 0.0), (300.0, 0.0), (300.0, 100.0))
        signed = ((200.0, -0.0), (300.0, -0.0), (300.0, 100.0))
        self.assertIs(lane_metrics(ints), lane_metrics(floats))
        self.assertIs(lane_metrics(floats), lane_metrics(signed))
        shared = lane_metrics(ints)
        for points in (ints, floats, signed):
            for distance in (0.0, 50.0, 100.0, 150.0, 200.0, 500.0):
                _same(
                    self,
                    shared.point_at_distance(points, distance),
                    point_at_distance(points, distance),
                    (points, distance),
                )
                for forward in (True, False):
                    _same(
                        self,
                        shared.heading_at_distance(points, distance, forward),
                        heading_at_distance(points, distance, forward),
                        (points, distance, forward),
                    )
            probe = (250.0, -0.0)
            _same(
                self,
                shared.distance_from_start(probe),
                distance_from_start(points, probe),
                points,
            )

    def test_huge_coordinates_are_not_shared_across_numeric_types(self):
        # Integer and float legs round differently this far out (2**54).
        big = 18014398509481984
        ints = ((1, -1), (big, 2 * big), (1, 2 * big))
        floats = tuple((float(x), float(y)) for x, y in ints)
        probe = (float(big), -1.0)
        for points in (ints, floats, ints):
            _same(
                self,
                lane_metrics(points).distance_from_start(probe),
                distance_from_start(points, probe),
                points,
            )
        self.assertIsNot(lane_metrics(ints), lane_metrics(floats))

    def test_nan_coordinates_do_not_crash(self):
        points = ((0.0, 0.0), (math.nan, 1.0), (2.0, 2.0))
        lane_metrics(points).heading_at_distance(points, 1.0)


if __name__ == "__main__":
    unittest.main()
