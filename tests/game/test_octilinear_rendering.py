"""Octilinear lines drawn on pygame surfaces (headless, deterministic pixels)."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path as FilesystemPath

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

from config import screen_color, station_color, station_size
from entity.metro import Metro
from entity.path import Path
from entity.station import Station
from geometry.circle import Circle
from geometry.point import Point
from geometry.rect import Rect
from line_geometry import locate, polyline_length
from path_handles import build_path_handles_for_state
from rendering.consist_layout import consist_layout
from rendering.layout import build_visual_path, project_metro_pose
from rendering.network_renderer import NetworkRenderer
from rendering.palette import display_color
from rendering.path_handle_renderer import PathHandleRenderer, removal_on_layout

pygame.init()

RED = (200, 30, 30)
# The restyle draws a line in the palette color nearest its hue, not the raw RGB.
DRAWN_RED = display_color(RED)
BACKGROUND = tuple(screen_color)


def _station(x, y, circle=True):
    shape = (
        Circle(station_color, station_size)
        if circle
        else Rect(station_color, 2 * station_size, 2 * station_size)
    )
    return Station(shape, Point(x, y))


def _line(positions, geometry="octilinear", color=RED):
    path = Path(color)
    path.line_geometry = geometry
    for x, y in positions:
        path.add_station(_station(x, y, circle=len(path.stations) % 2 == 0))
    return path


def _canvas(width=640, height=640):
    surface = pygame.Surface((width, height))
    surface.fill(BACKGROUND)
    return surface


def _rgb(surface, x, y):
    return tuple(surface.get_at((round(x), round(y))))[:3]


class TestBentLineIsDrawnAsLegs(unittest.TestCase):
    # Stations (100, 300) and (400, 100): a horizontal leg to the corner (200, 300)
    # then a 45 degree leg up to (400, 100).
    POSITIONS = ((100, 300), (400, 100))

    def setUp(self):
        self.path = _line(self.POSITIONS)
        self.surface = _canvas()
        NetworkRenderer().draw(self.surface, [self.path])

    def test_the_horizontal_and_diagonal_legs_are_painted(self):
        self.assertEqual(_rgb(self.surface, 150, 300), DRAWN_RED)
        self.assertEqual(_rgb(self.surface, 300, 200), DRAWN_RED)
        self.assertEqual(_rgb(self.surface, 350, 150), DRAWN_RED)

    def test_the_straight_chord_between_the_stations_is_not_painted(self):
        # The chord midpoint is 35 px from the diagonal leg, far outside the stroke.
        self.assertEqual(_rgb(self.surface, 250, 200), BACKGROUND)
        self.assertEqual(_rgb(self.surface, 200, 267), BACKGROUND)

    def test_the_bend_is_rounded_off_the_sharp_corner(self):
        # The rounded curve passes 7.6 px inside the corner: the corner pixel itself
        # is bare, the curve's midpoint is painted.
        self.assertEqual(_rgb(self.surface, 200, 300), BACKGROUND)
        self.assertEqual(_rgb(self.surface, 197, 293), DRAWN_RED)

    def test_straight_geometry_still_draws_the_chord(self):
        straight = _line(self.POSITIONS, "straight")
        surface = _canvas()
        NetworkRenderer().draw(surface, [straight])
        self.assertEqual(_rgb(surface, 250, 200), DRAWN_RED)
        self.assertEqual(_rgb(surface, 150, 300), BACKGROUND)

    def test_rendering_is_deterministic(self):
        again = _canvas()
        NetworkRenderer().draw(again, [self.path])
        self.assertEqual(
            pygame.image.tobytes(again, "RGB"),
            pygame.image.tobytes(self.surface, "RGB"),
        )

    def test_the_cache_key_separates_geometries_of_the_same_stations(self):
        renderer = NetworkRenderer()
        renderer.draw(self.surface, [self.path])
        self.path.line_geometry = "straight"
        self.path.rebuild_geometry()
        renderer.draw(self.surface, [self.path])
        self.assertEqual(renderer.cache_rebuild_count, 2)


class TestRubberBandAndLegacyDraw(unittest.TestCase):
    def test_the_rubber_band_to_the_cursor_is_octilinear_too(self):
        path = _line(((100, 300),))
        path.set_temporary_point(Point(400, 100))
        surface = _canvas()
        NetworkRenderer().draw(surface, [path])
        self.assertEqual(_rgb(surface, 150, 300), DRAWN_RED)
        self.assertEqual(_rgb(surface, 300, 200), DRAWN_RED)
        self.assertEqual(_rgb(surface, 250, 200), BACKGROUND)

    def test_straight_rubber_band_is_the_direct_chord(self):
        path = _line(((100, 300),), "straight")
        path.set_temporary_point(Point(400, 100))
        surface = _canvas()
        NetworkRenderer().draw(surface, [path])
        self.assertEqual(_rgb(surface, 250, 200), DRAWN_RED)

    def test_the_legacy_direct_draw_follows_the_legs(self):
        path = _line(((100, 300), (400, 100)))
        surface = _canvas()
        path.draw(surface, 0)
        self.assertEqual(_rgb(surface, 150, 300), RED)
        self.assertEqual(_rgb(surface, 300, 200), RED)
        self.assertEqual(_rgb(surface, 250, 200), BACKGROUND)


class TestShorteningPreviewFollowsTheBend(unittest.TestCase):
    def setUp(self):
        self.path = _line(((100, 300), (400, 100)))
        self.layout = NetworkRenderer().draw(_canvas(), [self.path])[0]
        a, b = (station.position.to_tuple() for station in self.path.stations)
        self.raw = (a, b)

    def test_the_removed_hop_is_projected_as_its_whole_polyline(self):
        removal = removal_on_layout(self.path, self.layout, self.raw)
        self.assertEqual(removal, tuple(self.layout.segments[0].points))
        reverse = removal_on_layout(self.path, self.layout, self.raw[::-1])
        self.assertEqual(reverse, tuple(reversed(self.layout.segments[0].points)))

    def test_the_dashes_run_along_the_legs_not_the_chord(self):
        removal = removal_on_layout(self.path, self.layout, self.raw)
        surface = _canvas()
        PathHandleRenderer().draw_shortening_removal(surface, removal, color=RED)
        changed = lambda x, y: _rgb(surface, x, y) != BACKGROUND  # noqa: E731
        near_leg = any(changed(x, 300) for x in range(130, 190))
        near_diagonal = any(changed(x, 500 - x) for x in range(250, 390))
        on_chord = any(changed(x, 300 - (x - 100) * 2 / 3) for x in range(235, 265))
        self.assertTrue(near_leg)
        self.assertTrue(near_diagonal)
        self.assertFalse(on_chord)

    def test_a_straight_hop_still_returns_just_its_two_ends(self):
        straight = _line(((100, 300), (400, 100)), "straight")
        layout = NetworkRenderer().draw(_canvas(), [straight])[0]
        removal = removal_on_layout(straight, layout, self.raw)
        self.assertEqual(removal, (layout.segments[0].start, layout.segments[0].end))


class TestParallelLanes(unittest.TestCase):
    def test_two_lines_over_the_same_stations_run_side_by_side_through_the_bend(self):
        first = _line(((100, 300), (400, 100)), color=(200, 30, 30))
        second = _line(((100, 300), (400, 100)), color=(30, 30, 200))
        layouts = NetworkRenderer().draw(_canvas(), [first, second])
        lane_a = layouts[0].segments[0].points
        lane_b = layouts[1].segments[0].points
        self.assertEqual(len(lane_a), len(lane_b))
        gaps = [math.dist(a, b) for a, b in zip(lane_a, lane_b)]
        # One lane spacing apart on each straight stretch, never touching or crossing.
        self.assertTrue(all(gap > 9 for gap in gaps), gaps)
        self.assertAlmostEqual(gaps[0], 10.0, places=6)
        self.assertAlmostEqual(gaps[-1], 10.0, places=6)

    def test_a_reverse_direction_line_overlays_the_same_lane(self):
        forward = build_visual_path(_line(((100, 300), (400, 100))), 0.5, 10)
        backward = build_visual_path(_line(((400, 100), (100, 300))), 0.5, 10)
        self.assertEqual(forward.segments[0].points, backward.segments[0].points[::-1])


class TestMetroPoseOnTheBend(unittest.TestCase):
    def setUp(self):
        self.path = _line(((100, 300), (400, 100)))
        self.metro = Metro()
        self.path.add_metro(self.metro)
        self.layout = build_visual_path(self.path, 0.0, 10)

    def test_pose_stays_on_the_drawn_polyline_with_leg_headings(self):
        seen = set()
        for _ in range(400):
            self.path.move_metro(self.metro, 5)
            if self.metro.current_station is not None:
                break
            pose = project_metro_pose(self.path, self.metro, self.layout)
            points = self.layout.segments[0].points
            index, fraction = locate(points, pose.position)
            a, b = points[index], points[index + 1]
            nearest = (a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction)
            self.assertLess(math.dist(nearest, pose.position), 1e-9)
            seen.add(round(pose.heading_degrees, 3))
        self.assertIn(0.0, seen)
        self.assertIn(-45.0, seen)
        self.assertTrue(any(-45.0 < h < 0.0 for h in seen), "the fillet sweeps")

    def test_pose_progress_is_the_arc_fraction_of_the_visual_polyline(self):
        for _ in range(60):
            self.path.move_metro(self.metro, 5)
        pose = project_metro_pose(self.path, self.metro, self.layout)
        points = self.layout.segments[0].points
        total = polyline_length(points)
        index, fraction = locate(points, pose.position)
        before = polyline_length(points[: index + 1])
        walked = before + fraction * math.dist(points[index], points[index + 1])
        self.assertAlmostEqual(pose.progress, walked / total, places=9)

    def test_pose_stays_on_an_inner_lane_whose_bend_lost_its_arc(self):
        # An "original" bend is rounded on the centreline, but a lane three
        # lanes inside it is a sharp corner (the arc radius goes negative), so
        # the two polylines have different vertex counts. The train must still
        # be drawn on the drawn lane, not on the chord between its ends.
        path = _line(((100, 300), (400, 100)), geometry="original")
        metro = Metro()
        path.add_metro(metro)
        logical = path.segments[0].polyline
        layout = next(
            built
            for order in (3.0, -3.0)
            for built in [build_visual_path(path, order, 10)]
            if len(built.segments[0].points) not in (0, len(logical))
        )
        points = layout.segments[0].points
        worst = 0.0
        for _ in range(400):
            path.move_metro(metro, 5)
            if metro.current_station is not None:
                break
            pose = project_metro_pose(path, metro, layout)
            index, fraction = locate(points, pose.position)
            a, b = points[index], points[index + 1]
            nearest = (a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction)
            worst = max(worst, math.dist(nearest, pose.position))
        self.assertLess(
            worst,
            1e-6,
            f"the train was drawn up to {worst:.1f} units off its inner lane "
            f"({len(logical)}-point track, {len(points)}-point lane)",
        )

    def test_the_train_is_drawn_on_its_own_lane_when_lines_share_a_hop(self):
        other = _line(((100, 300), (400, 100)), color=(30, 30, 200))
        layouts = [
            build_visual_path(self.path, -0.5, 10),
            build_visual_path(other, 0.5, 10),
        ]
        for _ in range(60):
            self.path.move_metro(self.metro, 5)
        pose = project_metro_pose(self.path, self.metro, layouts[0])
        logical = self.metro.position.to_tuple()
        # Shifted by half a lane from the logical (centreline) position.
        self.assertAlmostEqual(math.dist(logical, pose.position), 5.0, delta=0.6)


class TestConsistFollowsTheBend(unittest.TestCase):
    def test_carriages_trail_the_locomotive_along_the_polyline(self):
        path = _line(((100, 300), (400, 100), (400, 500)))
        metro = Metro()
        path.add_metro(metro)
        layout = build_visual_path(path, 0.0, 10)
        segment = layout.segments[0]
        for _ in range(400):
            path.move_metro(metro, 5)
            if path.segments[metro.current_segment_idx] is path.path_segments[1]:
                break
            pose = project_metro_pose(path, metro, layout)
            if pose.logical_segment_index != 0 or pose.progress < 0.55:
                continue
            carriages = consist_layout(layout, pose, 2, 24.0)
            self.assertEqual(len(carriages), 2)
            for ordinal, carriage in enumerate(carriages, start=1):
                index, fraction = locate(segment.points, carriage.position)
                a, b = segment.points[index], segment.points[index + 1]
                nearest = (
                    a[0] + (b[0] - a[0]) * fraction,
                    a[1] + (b[1] - a[1]) * fraction,
                )
                self.assertLess(math.dist(nearest, carriage.position), 1e-9)
                walked = _arc(segment.points, carriage.position)
                head = _arc(segment.points, pose.position)
                self.assertAlmostEqual(head - walked, 24.0 * ordinal, places=6)
            return
        self.fail("the train never reached the second half of the bent hop")


def _arc(points, position):
    index, fraction = locate(points, position)
    return polyline_length(points[: index + 1]) + fraction * math.dist(
        points[index], points[index + 1]
    )


class _State:
    def __init__(self, paths, stations):
        self.paths = paths
        self.stations = stations


class TestHandlesSitOnTheDrawnLine(unittest.TestCase):
    def test_insert_handle_anchor_is_the_midpoint_of_the_bent_lane(self):
        path = _line(((100, 300), (400, 100)))
        state = _State([path], list(path.stations))
        handles = build_path_handles_for_state(state, path, viewport_size=(1920, 1080))
        insert = next(h for h in handles if h.kind == "insert")
        layout = build_visual_path(path, 0.0, 10)
        points = layout.segments[0].points
        index, fraction = locate(points, insert.anchor)
        a, b = points[index], points[index + 1]
        nearest = (a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction)
        self.assertLess(math.dist(nearest, insert.anchor), 1e-6)
        total = polyline_length(points)
        walked = polyline_length(points[: index + 1]) + fraction * math.dist(a, b)
        self.assertAlmostEqual(walked, total / 2, delta=1e-6)

    def test_endpoint_handles_leave_along_the_first_and_last_legs(self):
        path = _line(((100, 300), (400, 100)))
        state = _State([path], list(path.stations))
        handles = {
            h.kind: h
            for h in build_path_handles_for_state(
                state, path, viewport_size=(1920, 1080)
            )
        }
        # Start handle sits left of the start station (horizontal first leg); the end
        # handle continues the 45 degree leg beyond the end station.
        self.assertLess(handles["start"].anchor[0], 100)
        self.assertAlmostEqual(handles["start"].anchor[1], 300, delta=1e-6)
        end = handles["end"].anchor
        self.assertAlmostEqual(end[0] - 400, 100 - end[1], delta=1e-6)
        self.assertGreater(end[0], 400)


class TestScreenshotArtifact(unittest.TestCase):
    def test_writes_an_optional_review_screenshot_under_output(self):
        # Review aid only (output/ is git-ignored): a small network exercising both
        # bend directions, parallel lanes and a looped line.
        lines = [
            _line(((120, 520), (520, 300), (520, 120)), color=(214, 56, 48)),
            _line(((120, 520), (520, 300), (700, 520)), color=(38, 120, 210)),
            _line(((700, 520), (300, 640), (120, 520)), color=(40, 160, 90)),
        ]
        surface = _canvas(820, 720)
        NetworkRenderer().draw(surface, lines)
        for line in lines:
            for station in line.stations:
                station.draw(surface)
        target = os.environ.get("MINI_METRO_OCTILINEAR_SCREENSHOT")
        if target:
            FilesystemPath(target).parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(surface, target)
        self.assertEqual(surface.get_size(), (820, 720))


if __name__ == "__main__":
    unittest.main()
