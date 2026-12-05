"""GPU rendering with a one-pixel alpha fringe (``rendering.gpu``).

Every fill and stroke gets a strip fading from the shape's colour to transparent,
kept one device pixel wide at any zoom. The mesh tests need no GPU; the render test skips
where no OpenGL context can be made (headless CI).
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

from rendering.gpu import mesh

RED = (1.0, 0.0, 0.0, 1.0)


def _triangles(vertices: np.ndarray) -> np.ndarray:
    return vertices.reshape(-1, 3, mesh.FLOATS)


def _split(vertices: np.ndarray):
    """(body, fringe) triangles: a fringe triangle has a vertex pushed outward."""

    triangles = _triangles(vertices)
    pushed = np.any(triangles[:, :, 2:4] != 0, axis=(1, 2))
    return triangles[~pushed], triangles[pushed]


def _area(triangles: np.ndarray) -> float:
    total = 0.0
    for a, b, c in triangles[:, :, :2]:
        total += abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2
    return total


class FringeMeshTest(unittest.TestCase):
    def test_a_stroke_is_opaque_inside_and_fades_out_along_its_normals(self):
        vertices = mesh.stroke_polyline([(0, 0), (100, 0)], 10, RED, round_caps=False)
        body, fringe = _split(vertices)
        self.assertTrue(np.all(body[:, :, 7] == 1.0))
        self.assertAlmostEqual(_area(body), 100 * 10, places=3)
        outer = fringe.reshape(-1, mesh.FLOATS)
        outer = outer[np.any(outer[:, 2:4] != 0, axis=1)]
        self.assertTrue(np.all(outer[:, 7] == 0.0), "a fringe fades to clear")
        for x, y, fx, fy, *_ in outer:
            self.assertAlmostEqual(abs(fy), 1.0)
            self.assertEqual(np.sign(fy), np.sign(y), "and points away from the line")

    def test_polygon_fringes_point_out_of_the_shape_for_either_winding(self):
        from shapely.geometry import Point as ShapelyPoint
        from shapely.geometry import Polygon

        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        for ring in (square, square[::-1]):
            vertices = mesh.fill_polygon(ring, RED)
            outer = vertices[np.any(vertices[:, 2:4] != 0, axis=1)]
            self.assertTrue(len(outer))
            shape = Polygon(ring)
            for x, y, fx, fy, *_ in outer:
                pushed = ShapelyPoint(x + 0.5 * fx, y + 0.5 * fy)
                self.assertFalse(shape.contains(pushed), (ring, x, y, fx, fy))

    def test_a_zero_area_polygon_draws_nothing(self):
        self.assertEqual(len(mesh.fill_polygon([(0, 0), (10, 0), (20, 0)], RED)), 0)

    def test_a_concave_fill_covers_exactly_its_polygon(self):
        u_shape = [(0, 0), (30, 0), (30, 30), (20, 30), (20, 10), (10, 10), (10, 30)]
        u_shape.append((0, 30))
        body, fringe = _split(mesh.fill_polygon(u_shape, RED))
        self.assertAlmostEqual(_area(body), 30 * 30 - 10 * 20, places=3)
        self.assertEqual(len(fringe), 2 * len(u_shape))


class FringeRenderTest(unittest.TestCase):
    def setUp(self):
        try:
            import moderngl

            self.ctx = moderngl.create_standalone_context()
        except Exception as error:  # no OpenGL here (headless CI)
            self.skipTest(f"no OpenGL context: {error}")
        self.addCleanup(self.ctx.release)

    def test_a_line_edge_is_softened_not_stepped(self):
        from rendering.gpu.renderer import GPURenderer

        size = (200, 100)
        fbo = self.ctx.simple_framebuffer(size, components=4)
        fbo.use()
        renderer = GPURenderer(self.ctx)
        for name, value in (
            ("u_origin", (0.0, 0.0)),
            ("u_scale", 1.0),
            ("u_size", size),
            ("u_offset", (0.0, 0.0)),
            ("u_fringe", 1.0),
        ):
            renderer.program[name].value = value
        self.ctx.clear(1.0, 1.0, 1.0, 1.0)
        # Slightly tilted, so its edges cross pixel rows at fractions.
        vao, _ = renderer._vao(mesh.stroke_polyline([(10, 45), (190, 55)], 10, RED))
        vao.render()
        image = np.frombuffer(fbo.read(components=3), np.uint8).reshape(100, 200, 3)
        greens = [int(p[1]) for p in image[::-1, 100]]  # 255 off the line, 0 on it
        self.assertIn(0, greens)
        self.assertTrue(
            any(0 < g < 255 for g in greens), "the edge has in-between shades"
        )


class MeshCacheTest(unittest.TestCase):
    """A replaced mesh frees its GPU objects, and every input that shapes a mesh is
    in its key (moderngl frees nothing on its own)."""

    def renderer(self):
        from unittest import mock

        from rendering.gpu.renderer import GPURenderer

        renderer = GPURenderer.__new__(GPURenderer)
        renderer._meshes = {}
        renderer._layouts = (None, {})
        renderer._vao = lambda vertices: (mock.Mock(), mock.Mock())
        return renderer

    def test_a_new_key_frees_the_old_mesh(self):
        renderer = self.renderer()
        first = renderer._cached("lines", 1, lambda: None)
        held = renderer._meshes["lines"]
        self.assertIs(renderer._cached("lines", 1, lambda: None), first)
        renderer._cached("lines", 2, lambda: None)
        held[1].release.assert_called_once()
        held[2].release.assert_called_once()

    def test_outline_width_and_style_are_in_the_keys(self):
        from dataclasses import replace
        from types import SimpleNamespace

        from rendering.network_renderer import NetworkStyle
        from rendering.theme import theme_for

        renderer = self.renderer()
        renderer.style = NetworkStyle()
        theme = theme_for(None)
        host = SimpleNamespace(map_definition=None, paths=())
        renderer._water_mesh(host, theme)
        key = renderer._meshes["water"][0]
        renderer._water_mesh(
            host, replace(theme, water_outline_width=theme.water_outline_width + 2)
        )
        self.assertNotEqual(renderer._meshes["water"][0], key)
        renderer._line_mesh(host, theme)
        key = renderer._meshes["lines"][0]
        renderer.style = replace(
            renderer.style, stroke_width=renderer.style.stroke_width + 2
        )
        renderer._line_mesh(host, theme)
        self.assertNotEqual(renderer._meshes["lines"][0], key)


if __name__ == "__main__":
    unittest.main()
