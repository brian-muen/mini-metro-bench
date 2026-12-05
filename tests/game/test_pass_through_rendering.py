"""A line is drawn hollow where it runs over a station it does not stop at.

When a track passes within 27 units of a station without connecting it, the line
is hollow within 72 game units of that station. It keeps two edges 0.3 of its
width and leaves the middle open.
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from rendering.layout import VisualPath, VisualSegment
from rendering.network_renderer import NetworkStyle, _render_layouts_surface
from rendering.pass_through import NEAR, REACH, hollow_spans

Y = 60.0


def _line(start_id="A", end_id="B"):
    hop = VisualSegment(0, "path", (20.0, Y), (380.0, Y), start_id, end_id)
    return VisualPath("L", (220, 40, 40), 0.0, False, (hop,))


def _render(stations, line=None):
    style = NetworkStyle(stroke_width=10, halo_width=10, terminal_stub=0)
    return _render_layouts_surface(
        (400, 120), (line or _line(),), style, stations=stations
    )


class HollowSpanTest(unittest.TestCase):
    def test_a_station_on_the_track_opens_the_stretch_around_it(self):
        spans = hollow_spans([(0.0, 0.0), (400.0, 0.0)], (200.0, 0.0))
        self.assertEqual(len(spans), 1)
        (x0, _), (x1, _) = spans[0][0], spans[0][-1]
        self.assertAlmostEqual(x0, 200 - REACH)
        self.assertAlmostEqual(x1, 200 + REACH)

    def test_a_station_beside_the_track_does_not(self):
        self.assertEqual(
            hollow_spans([(0.0, 0.0), (400.0, 0.0)], (200.0, NEAR + 1)), []
        )
        self.assertTrue(hollow_spans([(0.0, 0.0), (400.0, 0.0)], (200.0, NEAR - 1)))

    def test_a_bent_hop_is_followed_round_its_corner(self):
        spans = hollow_spans([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)], (100.0, 0.0))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0][1], (100.0, 0.0))


class HollowRenderingTest(unittest.TestCase):
    def test_the_middle_opens_and_the_edges_stay(self):
        surface = _render((("X", (200.0, Y)),))
        self.assertLess(surface.get_at((200, int(Y))).a, 80)  # open middle
        self.assertGreater(surface.get_at((200, int(Y) - 4)).a, 200)  # an edge
        self.assertGreater(surface.get_at((200, int(Y) + 4)).a, 200)
        self.assertGreater(surface.get_at((60, int(Y))).a, 200)  # solid elsewhere

    def test_the_hops_own_stations_and_far_ones_leave_it_solid(self):
        for stations in ((("A", (200.0, Y)),), (("X", (200.0, Y + 40)),)):
            surface = _render(stations)
            self.assertGreater(surface.get_at((200, int(Y))).a, 200, stations)


if __name__ == "__main__":
    unittest.main()
