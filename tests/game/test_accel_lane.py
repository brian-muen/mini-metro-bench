"""The compiled lane kernel returns bit for bit what LaneMetrics' Python does.

Random and adversarial lanes, positions and distances are run through each
``LaneMetrics`` method twice, once with the kernel and once with it detached,
and the results (float bits, types, exceptions) must agree. Skipped when the
kernel is not built (``python scripts/build_accel.py``).
"""

import math
import os
import random
import struct
import sys
import unittest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import line_geometry
from line_geometry import LaneMetrics

SPECIAL = [0.0, -0.0, 1e-310, -1e-310, 5e-324, math.inf, -math.inf, math.nan]
SPECIAL += [1e300, -1e300, 2.0**24, 2.0**53, 0.5, 1 / 3, -180.0]
ODD = [2**24 - 1, -(2**24) + 1, 2**24, 2**30, 2**60, True, False]


def _bits(value):
    if type(value) is float:
        return ("float", struct.pack("<d", value))
    if type(value) is tuple:
        return ("tuple", tuple(_bits(item) for item in value))
    return (type(value).__name__, value)


def _outcome(call):
    try:
        return ("returned", _bits(call()))
    except Exception as error:
        return ("raised", type(error).__name__, str(error))


class _Case:
    def __init__(self, rng):
        self.rng = rng

    def number(self, kind):
        roll = self.rng.random()
        if roll < 0.03:
            return self.rng.choice(SPECIAL)
        if roll < 0.05:
            return self.rng.choice(ODD)
        if kind == "int":
            return self.rng.randint(-1500, 1500)
        if kind == "small":
            return self.rng.randint(-4, 4) + self.rng.choice([0, 0.5, 0.25, 1e-9])
        return self.rng.uniform(-2000, 2000)

    def points(self):
        kind = self.rng.choice(["int", "float", "small", "mixed", "octilinear"])
        points = []
        for _ in range(self.rng.randint(2, 6)):
            if kind == "octilinear" and points:
                x, y = points[-1]
                step = self.rng.randint(0, 300)
                dx, dy = self.rng.choice([(1, 0), (0, 1), (1, 1), (1, -1), (-1, 1)])
                point = (x + dx * step, y + dy * step)
            else:
                k = self.rng.choice(["int", "float"]) if kind == "mixed" else kind
                point = (self.number(k), self.number(k))
            if points and self.rng.random() < 0.1:
                point = points[-1]
            points.append(point)
        return tuple(points)

    def position(self, points):
        if self.rng.random() < 0.4:
            base = self.rng.choice(points)
            nudge = self.rng.choice([0, 1e-13, -1e-13, 0.5, 3])
            return (base[0] + nudge, base[1])
        kind = self.rng.choice(["int", "float", "small"])
        return (self.number(kind), self.number(kind))

    def distance(self, metrics):
        roll = self.rng.random()
        total = metrics.total if type(metrics.total) is float else 0.0
        if roll < 0.1:
            return self.rng.choice(SPECIAL + ODD + [0, -1])
        if roll < 0.3:
            return self.rng.choice(metrics._before + metrics._lengths + (total,))
        if roll < 0.4:
            return self.rng.randint(-5, 2000)
        return self.rng.uniform(-10, total + 10 if math.isfinite(total) else 10)


@unittest.skipIf(line_geometry._lane_kernel is None, "lane kernel not built")
class AccelLaneTest(unittest.TestCase):
    def test_every_method_matches_the_python_code(self):
        rng = random.Random(20261024)
        case = _Case(rng)
        built = 0
        for _ in range(60_000):
            points = case.points()
            metrics = LaneMetrics(points)
            built += metrics._kernel is not None
            plain = LaneMetrics.__new__(LaneMetrics)
            for slot in ("_legs", "_lengths", "_before", "total"):
                setattr(plain, slot, getattr(metrics, slot))
            plain._kernel = None
            caller_points = points
            if rng.random() < 0.2:
                caller_points = tuple(
                    tuple(float(c) if type(c) is int else c for c in point)
                    for point in points
                )
            if rng.random() < 0.02:
                caller_points = caller_points[:-1]
            position = case.position(points)
            if rng.random() < 0.02:
                position = list(position)
            distance = case.distance(metrics)
            forward = rng.choice([True, False, True, 1, 0])
            for name, args in (
                ("locate", (position,)),
                ("distance_from_start", (position,)),
                ("point_at_distance", (caller_points, distance)),
                ("heading_at_distance", (caller_points, distance, forward)),
            ):
                with self.subTest(method=name, points=points, args=args):
                    self.assertEqual(
                        _outcome(lambda: getattr(metrics, name)(*args)),
                        _outcome(lambda: getattr(plain, name)(*args)),
                    )
        self.assertGreater(built, 40_000)

    def test_lanes_with_no_legs_raise_like_the_python(self):
        for points in ((), ((0, 0),)):
            metrics = LaneMetrics(points)
            self.assertIsNone(metrics._kernel)
            with self.assertRaises(IndexError):
                metrics.distance_from_start((0, 0))

    def test_distance_from_start_uses_an_overridden_locate(self):
        class Custom(LaneMetrics):
            __slots__ = ()

            def locate(self, position):
                return (0, 1.0)

        class Open(LaneMetrics):
            pass

        self.assertEqual(Custom(((0, 0), (10, 0))).distance_from_start((0, 0)), 10.0)
        metrics = Open(((0, 0), (10, 0)))
        metrics.locate = lambda position: (0, 1.0)
        self.assertEqual(metrics.distance_from_start((0, 0)), 10.0)

        original = LaneMetrics.locate
        LaneMetrics.locate = lambda self, position: (0, 1.0)
        try:
            self.assertEqual(
                LaneMetrics(((0, 0), (10, 0))).distance_from_start((0, 0)), 10.0
            )
        finally:
            LaneMetrics.locate = original

    def test_distance_from_start_uses_a_locate_whose_code_was_replaced(self):
        code = LaneMetrics.locate.__code__
        LaneMetrics.locate.__code__ = (lambda self, position: (0, 1.0)).__code__
        try:
            self.assertEqual(
                LaneMetrics(((0, 0), (10, 0))).distance_from_start((0, 0)), 10.0
            )
        finally:
            LaneMetrics.locate.__code__ = code

    def test_tables_assigned_after_construction_are_the_ones_used(self):
        points = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))
        replacements = {
            "_legs": LaneMetrics(((0.0, 0.0), (0.0, 10.0), (10.0, 10.0)))._legs,
            "_lengths": (20.0, 5.0),
            "_before": (1.0, 30.0),
        }
        for name, table in replacements.items():
            with self.subTest(table=name):
                accelerated, plain = LaneMetrics(points), LaneMetrics(points)
                plain._kernel = None
                for metrics in (accelerated, plain):
                    setattr(metrics, name, table)
                for position in ((5.0, 0.0), (10.0, 4.0), (3.0, 8.0)):
                    self.assertEqual(
                        repr(accelerated.locate(position)),
                        repr(plain.locate(position)),
                    )
                    self.assertEqual(
                        repr(accelerated.distance_from_start(position)),
                        repr(plain.distance_from_start(position)),
                    )
                for distance in (0.0, 4.0, 12.0, 40.0):
                    self.assertEqual(
                        repr(accelerated.point_at_distance(points, distance)),
                        repr(plain.point_at_distance(points, distance)),
                    )
                    self.assertEqual(
                        repr(accelerated.heading_at_distance(points, distance)),
                        repr(plain.heading_at_distance(points, distance)),
                    )


if __name__ == "__main__":
    unittest.main()
