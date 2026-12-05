"""Stations, waiting passengers and trains on the GPU (``rendering.gpu`` stage 2).

They must draw the same picture as the software painters (``station_painter``,
``consist_painter``): the same sizes, colours, order and warning rules, now as fringed
meshes. The mesh tests need no GPU; the frame test skips where no OpenGL context can
be made (headless CI).
"""

import math
import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

from geometry.circle import Circle
from geometry.point import Point
from geometry.rect import Rect
from geometry.triangle import Triangle
from rendering.glyphs import shape_geometry
from rendering.gpu import entities, mesh
from rendering.palette import (
    PASSENGER_GLYPH_SCALE,
    STATION_OUTLINE_WIDTH,
    TIMER_COLOR,
    TIMER_TRACK_COLOR,
)
from rendering.station_painter import queue_slot_center
from rendering.theme import active

RED = (1.0, 0.0, 0.0, 1.0)


def _rgba(color) -> tuple:
    """``entities.rgba`` rounded as ``_colour`` rounds what a mesh holds."""

    return tuple(round(v, 4) for v in entities.rgba(color))


INK = _rgba(active().ink)


def _body(vertices: np.ndarray) -> np.ndarray:
    """Triangles with no fringe vertex: the opaque body of a mesh."""

    triangles = vertices.reshape(-1, 3, mesh.FLOATS)
    return triangles[~np.any(triangles[:, :, 2:4] != 0, axis=(1, 2))]


def _area(triangles: np.ndarray) -> float:
    a, b, c = triangles[:, 0, :2], triangles[:, 1, :2], triangles[:, 2, :2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (
        b[:, 1] - a[:, 1]
    )
    return float(np.abs(cross).sum() / 2)


def _colour(part: np.ndarray) -> tuple:
    return tuple(round(float(v), 4) for v in _body(part)[0, 0, 4:8])


def _realise(placements) -> list:
    """Each placement as the vertices it puts in the frame."""

    return [mesh.place(*p[:3], degrees=p.degrees, scale=p.scale) for p in placements]


def _station(shape, passengers=(), **extra):
    return SimpleNamespace(
        shape=shape,
        position=Point(500, 300),
        size=30,
        passengers=list(passengers),
        **extra,
    )


def _rider(shape):
    return SimpleNamespace(destination_shape=shape, wait_ms=0)


def _parts(station, **overrides):
    options = dict(
        current_time_ms=None,
        max_wait_ms=None,
        overcrowding_limit_ms=None,
        reduced_motion=False,
    )
    options.update(overrides)
    return _realise(entities.station_mesh(station, **options))


class FanAndPlaceTest(unittest.TestCase):
    def test_a_fan_covers_its_polygon_and_fringes_outward_for_either_winding(self):
        from shapely.geometry import Point as ShapelyPoint
        from shapely.geometry import Polygon

        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        for ring in (square, square[::-1]):
            vertices = mesh.fill_fan(ring, RED)
            self.assertAlmostEqual(_area(_body(vertices)), 100.0, places=4)
            outer = vertices[np.any(vertices[:, 2:4] != 0, axis=1)]
            self.assertTrue(len(outer))
            for x, y, fx, fy, *_ in outer:
                pushed = ShapelyPoint(x + 0.5 * fx, y + 0.5 * fy)
                self.assertFalse(Polygon(ring).contains(pushed), (ring, x, y))

    def test_a_flat_fan_draws_nothing(self):
        self.assertEqual(len(mesh.fill_fan([(0, 0), (5, 0), (10, 0)], RED)), 0)

    def test_place_turns_scales_and_recolours_but_keeps_the_fringe_one_pixel(self):
        local = mesh.fill_fan([(0, 0), (10, 0), (10, 10), (0, 10)], (1, 1, 1, 1))
        placed = mesh.place(
            mesh.indexed(local),
            (100.0, 50.0),
            (0.0, 0.5, 0.0, 0.5),
            degrees=90.0,
            scale=2.0,
        )
        # (10, 0) turned a quarter clockwise on screen and doubled is (0, 20).
        self.assertTrue(np.any(np.all(np.isclose(placed[:, :2], (100, 70)), axis=1)))
        self.assertAlmostEqual(_area(_body(placed)), 400.0, places=3)
        np.testing.assert_allclose(
            np.hypot(placed[:, 2], placed[:, 3]),
            np.hypot(local[:, 2], local[:, 3]),
            atol=1e-5,
        )
        np.testing.assert_allclose(placed[:, 7], local[:, 7] * 0.5)
        self.assertTrue(np.all(placed[:, 4:7] == (0.0, 0.5, 0.0)))


def _reference(placement) -> np.ndarray:
    """One placement as a triangle list, vertex by vertex (no numpy batching)."""

    local, (cx, cy), (r, g, b, a), degrees, scale = placement
    cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    out = []
    for x, y, fx, fy, _, _, _, alpha in local.vertices[local.indices]:
        out.append(
            (
                cx + scale * (cosine * x - sine * y),
                cy + scale * (sine * x + cosine * y),
                cosine * fx - sine * fy,
                sine * fx + cosine * fy,
                r,
                g,
                b,
                alpha * a,
            )
        )
    return np.array(out, dtype="f4")


class PlaceManyTest(unittest.TestCase):
    def test_indexing_keeps_every_triangle_in_order(self):
        soup = mesh.fill_polygon([(0, 0), (30, 0), (30, 30), (15, 10), (0, 30)], RED)
        local = mesh.indexed(soup)
        self.assertLess(len(local.vertices), len(soup))
        np.testing.assert_array_equal(local.vertices[local.indices], soup)

    def test_one_pass_places_each_mesh_in_order(self):
        square = mesh.indexed(
            mesh.fill_fan([(0, 0), (4, 0), (4, 4), (0, 4)], (1, 1, 1, 1))
        )
        disc = entities._solid(5.0)
        placements = [
            mesh.Placed(square, (10.0, 20.0), RED, 30.0, 2.0),
            mesh.Placed(disc, (-5.0, 7.0), (0.0, 0.0, 1.0, 0.25)),
            mesh.Placed(square, (0.0, 0.0), RED, -90.0, 0.5),
        ]
        vertices, indices = mesh.place_many(placements)
        expected = np.concatenate([_reference(p) for p in placements])
        np.testing.assert_allclose(vertices[indices], expected, atol=1e-4)


class StationMeshTest(unittest.TestCase):
    def test_a_hollow_station_then_its_queue_in_ink_right_of_it(self):
        riders = [_rider(Triangle((0, 0, 0), 10)), _rider(Circle((0, 0, 0), 8))]
        parts = _parts(_station(Circle((0, 0, 0), 30), riders))
        self.assertEqual(len(parts), 4)
        outline, inside, *queue = parts
        self.assertEqual(_colour(outline), INK)
        self.assertEqual(_colour(inside), _rgba(active().station_fill))
        # The ink shows only as the outline ring around the inside.
        ring = math.pi * (30**2 - (30 - STATION_OUTLINE_WIDTH) ** 2)
        self.assertAlmostEqual(
            _area(_body(outline)) - _area(_body(inside)), ring, delta=ring * 0.02
        )
        for index, (part, rider) in enumerate(zip(queue, riders)):
            self.assertEqual(_colour(part), INK)
            extent = 10 if index == 0 else 8
            slot = queue_slot_center((500.0, 300.0), 30.0, extent, index)
            body = _body(part)[:, :, :2].reshape(-1, 2)
            centre = (body.min(axis=0) + body.max(axis=0)) / 2
            # Centred across its slot (a triangle's height sits off its centre).
            self.assertAlmostEqual(centre[0], slot[0], delta=0.5)
        circle_queue = _body(queue[1])[:, :, :2].reshape(-1, 2)
        span = circle_queue.max(axis=0) - circle_queue.min(axis=0)
        self.assertAlmostEqual(span[0], 2 * 8 * PASSENGER_GLYPH_SCALE, delta=0.2)

    def test_a_polygon_station_insets_its_outline(self):
        parts = _parts(_station(Rect((0, 0, 0), 60, 60)))
        outline, inside = parts
        inner = 60 - 2 * STATION_OUTLINE_WIDTH
        self.assertAlmostEqual(_area(_body(outline)), 3600, places=2)
        self.assertAlmostEqual(_area(_body(inside)), inner * inner, places=2)

    def test_an_unlock_blink_hides_the_station_but_not_the_overcrowding_wedge(self):
        hidden = _station(
            Circle((0, 0, 0), 30),
            [_rider(Circle((0, 0, 0), 8))],
            overcrowding_ms=500,
            is_unlock_blink_visible=lambda now: False,
        )
        self.assertEqual(_parts(hidden, current_time_ms=10), [])
        wedge = _parts(hidden, current_time_ms=10, overcrowding_limit_ms=1000)
        self.assertEqual(
            [_colour(p) for p in wedge],
            [_rgba(TIMER_TRACK_COLOR), _rgba(TIMER_COLOR)],
        )
        # Reduced motion holds the station steady through the blink.
        steady = _parts(hidden, current_time_ms=10, reduced_motion=True)
        self.assertEqual(len(steady), 3)

    def test_the_timer_wedge_sweeps_clockwise_from_the_top(self):
        half = _parts(
            _station(Circle((0, 0, 0), 30), overcrowding_ms=500),
            overcrowding_limit_ms=1000,
        )
        track, wedge = half[:2]
        radius = 30 * 1.75
        self.assertAlmostEqual(
            _area(_body(wedge)), math.pi * radius**2 / 2, delta=radius**2 * 0.01
        )
        # Half a turn clockwise from the top covers the right-hand side.
        xs = _body(wedge)[:, :, 0]
        self.assertGreaterEqual(xs.min(), 500 - 1e-3)

    def test_the_legacy_wedge_waits_for_its_start_fraction(self):
        riders = [SimpleNamespace(destination_shape=Circle((0, 0, 0), 8), wait_ms=100)]
        early = _parts(_station(Circle((0, 0, 0), 30), riders), max_wait_ms=1000)
        self.assertEqual(len(early), 3, "no wedge below a quarter")
        riders[0].wait_ms = 400
        late = _parts(_station(Circle((0, 0, 0), 30), riders), max_wait_ms=1000)
        self.assertEqual(_colour(late[0]), _rgba(TIMER_TRACK_COLOR))


class TrainMeshTest(unittest.TestCase):
    def body(self, riders, visible=lambda p: True, queue_outline=None, heading=0.0):
        placed = entities.body_mesh(
            centre=(200.0, 100.0),
            heading_degrees=heading,
            width=40.0,
            height=20.0,
            color=(0, 154, 160),
            capacity=6,
            per_row=3,
            rider_extent=5.0,
            riders=tuple(riders),
            is_rider_visible=visible,
            queue_outline=queue_outline,
        )
        return _realise(placed)

    def test_a_body_is_its_rectangle_in_the_line_colour_with_white_riders(self):
        riders = [_rider(Circle((0, 0, 0), 8)), _rider(Triangle((0, 0, 0), 10))]
        block, *drawn = self.body(riders)
        self.assertAlmostEqual(_area(_body(block)), 800.0, places=3)
        self.assertEqual(_colour(block), _rgba((0, 154, 160)))
        self.assertEqual(len(drawn), 2)
        self.assertTrue(all(_colour(p) == (1.0, 1.0, 1.0, 1.0) for p in drawn))

    def test_a_turned_body_turns_with_its_heading(self):
        (block,) = self.body([], heading=90.0)
        xs, ys = _body(block)[:, :, 0], _body(block)[:, :, 1]
        self.assertAlmostEqual(float(xs.max() - xs.min()), 20.0, places=3)
        self.assertAlmostEqual(float(ys.max() - ys.min()), 40.0, places=3)

    def test_hidden_riders_are_skipped_and_a_queued_body_is_outlined_beneath(self):
        riders = [_rider(Circle((0, 0, 0), 8)), _rider(Circle((0, 0, 0), 8))]
        parts = self.body(
            riders, visible=lambda p: p is riders[1], queue_outline=((9, 9, 9), 3)
        )
        outline, block, rider = parts
        self.assertEqual(_colour(outline), _rgba((9, 9, 9)))
        self.assertEqual(_colour(block), _rgba((0, 154, 160)))
        self.assertEqual(_colour(rider), (1.0, 1.0, 1.0, 1.0))


class EntityFrameTest(unittest.TestCase):
    """A real game frame: stations and a train with a carriage, drawn by both
    renderers, agree where each entity stands."""

    def setUp(self):
        try:
            import moderngl

            self.ctx = moderngl.create_standalone_context()
        except Exception as error:  # no OpenGL here (headless CI)
            self.skipTest(f"no OpenGL context: {error}")
        self.addCleanup(self.ctx.release)

    def test_gpu_and_software_frames_agree_on_stations_and_trains(self):
        import pygame

        from mediator import Mediator
        from rendering.game_renderer import GameRenderer
        from rendering.gpu.renderer import GPURenderer
        from rendering.theme import theme_for

        # A fixed city: on some, a train crosses a probe, and its edge is
        # antialiased on the GPU but hard in software.
        game = Mediator(seed=0)
        path = game.create_path_from_station_indices([0, 1, 2], loop=False)
        self.assertTrue(game.assign_locomotive(path))
        self.assertTrue(game.attach_carriage(path))
        for _ in range(600):
            game.increment_time(16)
        self.assertEqual(len(game.metros), 1)

        size = (1920, 1080)
        software = pygame.Surface(size)
        software.fill(theme_for(game.map_definition).background)
        GameRenderer().draw(software, game)
        expected = pygame.surfarray.array3d(software).swapaxes(0, 1)

        fbo = self.ctx.simple_framebuffer(size, components=4)
        fbo.use()
        renderer = GPURenderer(self.ctx)
        self.addCleanup(renderer.release)
        renderer.draw(game, size)
        drawn = np.frombuffer(fbo.read(components=3), np.uint8)
        drawn = drawn.reshape(size[1], size[0], 3)[::-1]

        def agree(x, y):
            x, y = round(x), round(y)
            return np.abs(drawn[y, x].astype(int) - expected[y, x]).max() <= 8

        for station in game.stations:
            centre = (station.position.left, station.position.top)
            self.assertTrue(agree(*centre), f"station fill at {centre}")
            # On the outline ring, inside its antialiased edges.
            geometry = shape_geometry(station.shape)
            # Every station shape's top (a flat edge or an apex) is above its centre.
            top = (
                -geometry
                if isinstance(geometry, float)
                else min(y for _, y in geometry)
            )
            edge = (centre[0], centre[1] + top + STATION_OUTLINE_WIDTH / 2)
            self.assertTrue(agree(*edge), f"station outline at {edge}")
        metro = game.metros[0]
        layouts = renderer._path_layouts(game)[1]
        head = renderer.interpolator.pose_for(path, metro, layouts[path.id], 1.0)
        # A body's corner holds no rider: it shows the line colour in both.
        heading = math.radians(head.heading_degrees)
        corner = (
            head.position[0]
            - math.cos(heading) * (metro.size - 3)
            + math.sin(heading) * (metro.size / 2 - 3),
            head.position[1]
            - math.sin(heading) * (metro.size - 3)
            - math.cos(heading) * (metro.size / 2 - 3),
        )
        self.assertTrue(agree(*corner), f"train body at {corner}")


if __name__ == "__main__":
    unittest.main()
