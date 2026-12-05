"""Draw the game on the GPU: fringed triangle meshes at the window's
own pixel resolution (``mesh`` holds the geometry; this module owns the shader).

The vertex shader pushes each fringe vertex out by one device pixel at the current
scale (1 / the node's scale), so every edge stays
one pixel soft at any zoom. Stage 1 drew the background, the water and the lines;
stage 2 adds stations, waiting passengers and trains (``entities``), rebuilt every
frame into one reused buffer; each open line end has its T-shaped handle. Band-water
crossing rails, station snap blips, edit previews and handles are still only the
software renderer's (``GameRenderer``); ``offscreen`` puts this world under its HUD.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rendering.gpu import entities, mesh
from rendering.layout import build_visual_path, centered_path_orders
from rendering.network_renderer import NetworkStyle, _layout_strokes, _path_signature
from rendering.palette import display_color
from rendering.theme import theme_for, using

FRINGE_PX = 1.0

_VERTEX = """
#version 330
uniform vec2 u_origin;
uniform float u_scale;
uniform vec2 u_size;
uniform vec2 u_offset;
uniform float u_fringe;
in vec2 in_pos;
in vec2 in_fringe;
in vec4 in_colour;
out vec4 v_colour;
void main() {
    vec2 world = in_pos + in_fringe * (u_fringe / u_scale);
    vec2 px = (world - u_origin) * u_scale + u_offset;
    gl_Position = vec4(px.x / u_size.x * 2.0 - 1.0, 1.0 - px.y / u_size.y * 2.0, 0.0, 1.0);
    v_colour = in_colour;
}
"""
_FRAGMENT = """
#version 330
in vec4 v_colour;
out vec4 f_colour;
void main() { f_colour = v_colour; }
"""


_rgba = entities.rgba


def camera(host: Any) -> tuple[float, float, float]:
    """World left, top and device pixels per world unit, as the software world uses."""

    if getattr(getattr(host, "map_definition", None), "world_layout", False):
        from london_world import camera as london_camera

        return london_camera(host)
    return (0.0, 0.0, 1.0)


class GPURenderer:
    def __init__(self, ctx: Any, interpolator: Any | None = None) -> None:
        """``interpolator`` (a ``MetroInterpolator``; a fresh one by default) places
        trains between simulation steps; its caller feeds it ``before_step`` and
        ``after_step`` as ``GameRenderer`` does."""
        import moderngl

        from rendering.interpolation import MetroInterpolator

        self.ctx = ctx
        self.program = ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.style = NetworkStyle()
        # name -> (key, vertex array, buffer); moderngl frees nothing by itself.
        self._meshes: dict[str, tuple[Any, Any, Any]] = {}
        # name -> (vertex array, vertex buffer, index buffer), rewritten every frame.
        self._streams: dict[str, tuple[Any, Any, Any]] = {}
        self.interpolator = interpolator or MetroInterpolator()
        self._layouts: tuple[Any, dict[str, Any]] = (None, {})

    def _vao(self, vertices: np.ndarray):
        """(vertex array, buffer) for ``vertices``, or (None, None) when empty."""
        if not len(vertices):
            return None, None
        buffer = self.ctx.buffer(vertices.astype("f4").tobytes())
        vao = self.ctx.vertex_array(
            self.program,
            [(buffer, "2f 2f 4f", "in_pos", "in_fringe", "in_colour")],
        )
        return vao, buffer

    def _cached(self, name: str, key: Any, build: Any):
        """The vertex array for ``name``, rebuilt (and the old one freed) on a new key."""
        held = self._meshes.get(name)
        if held is not None and held[0] == key:
            return held[1]
        if held is not None:
            for resource in held[1:]:
                if resource is not None:
                    resource.release()
        vao, buffer = self._vao(build())
        self._meshes[name] = (key, vao, buffer)
        return vao

    def _stream(self, name: str, frame: mesh.Indexed):
        """A vertex array drawing ``frame`` (an indexed mesh) this frame, or None
        when it is empty; its buffers are reused, reallocated only when short."""
        if not len(frame.indices):
            return None
        data = frame.vertices.astype("f4", copy=False).tobytes()
        index_data = frame.indices.astype("u4", copy=False).tobytes()
        held = self._streams.get(name)
        if held is None:
            buffer = self.ctx.buffer(reserve=max(len(data), 1 << 16), dynamic=True)
            index = self.ctx.buffer(reserve=max(len(index_data), 1 << 16), dynamic=True)
            vao = self.ctx.vertex_array(
                self.program,
                [(buffer, "2f 2f 4f", "in_pos", "in_fringe", "in_colour")],
                index_buffer=index,
                index_element_size=4,
            )
            held = self._streams[name] = (vao, buffer, index)
        vao, buffer, index = held
        for target, payload in ((buffer, data), (index, index_data)):
            if target.size < len(payload):
                target.orphan(max(len(payload), target.size * 2))
            target.write(payload)
        vao.vertices = len(frame.indices)
        return vao

    def release(self) -> None:
        """Free every GPU resource this renderer made."""
        for _, vao, buffer in self._meshes.values():
            for resource in (vao, buffer):
                if resource is not None:
                    resource.release()
        self._meshes.clear()
        for resources in self._streams.values():
            for resource in resources:
                resource.release()
        self._streams.clear()
        self.program.release()

    def _water_mesh(self, host: Any, theme: Any):
        map_definition = getattr(host, "map_definition", None)

        def build():
            parts = []
            for polygon in getattr(map_definition, "water", ()) or ():
                parts.append(mesh.fill_polygon(polygon, _rgba(theme.water)))
                if theme.water_outline is not None and theme.water_outline_width > 0:
                    parts.append(
                        mesh.stroke_polyline(
                            polygon,
                            theme.water_outline_width,
                            _rgba(theme.water_outline),
                            closed=True,
                        )
                    )
            return mesh.join(parts)

        return self._cached("water", (id(map_definition), theme), build)

    def _path_layouts(self, host: Any) -> tuple[Any, dict[str, Any]]:
        """(key, path id -> visual path), rebuilt only when a line or the style
        changes; the line mesh and the trains both read it."""
        paths = tuple(getattr(host, "paths", ()))
        orders = centered_path_orders(len(paths))
        key = (
            self.style,
            tuple(_path_signature(p, o) for p, o in zip(paths, orders)),
        )
        if self._layouts[0] != key:
            built = [
                build_visual_path(path, order, self.style.lane_spacing)
                for path, order in zip(paths, orders)
            ]
            self._layouts = (key, {layout.path_id: layout for layout in built})
        return self._layouts

    def _line_mesh(self, host: Any, theme: Any):
        layout_key, by_id = self._path_layouts(host)
        key = (theme, layout_key)

        def build():
            # Each line's hops, then the T-shaped handle past each open end, as
            # the software renderer strokes them.
            strokes = [
                (layout, _layout_strokes(layout, self.style))
                for layout in by_id.values()
            ]
            parts = []
            # A halo in the background colour under every line keeps crossings
            # readable, as the software renderer does.
            for _, polylines in strokes:
                for polyline in polylines:
                    parts.append(
                        mesh.stroke_polyline(
                            polyline,
                            self.style.halo_width,
                            _rgba(theme.background),
                        )
                    )
            for layout, polylines in strokes:
                colour = _rgba(display_color(layout.color))
                for polyline in polylines:
                    parts.append(
                        mesh.stroke_polyline(polyline, self.style.stroke_width, colour)
                    )
            return mesh.join(parts)

        return self._cached("lines", key, build)

    def draw(
        self,
        host: Any,
        size: tuple[int, int],
        alpha: float = 1.0,
        reduced_motion: bool = False,
    ) -> None:
        """Draw ``host`` onto the current framebuffer of ``size`` device pixels;
        ``alpha`` (0..1) places trains between the last two steps, and
        ``reduced_motion`` holds warning blinks steady, as in ``GameRenderer``."""

        theme = theme_for(getattr(host, "map_definition", None))
        left, top, scale = camera(host)
        # The software world's projection at every frame size: a device pixel is
        # (world - (left, top)) * scale, with no fitting or letterboxing, so the two
        # worlds line up under the same HUD whatever the surface's size.
        self.ctx.viewport = (0, 0, *size)
        self.ctx.clear(*_rgba(theme.background))
        self.program["u_origin"].value = (left, top)
        self.program["u_scale"].value = scale
        self.program["u_size"].value = size
        self.program["u_offset"].value = (0.0, 0.0)
        self.program["u_fringe"].value = FRINGE_PX
        with using(theme):
            layers = (
                self._water_mesh(host, theme),
                self._line_mesh(host, theme),
                self._stream(
                    "entities",
                    entities.world_entities(
                        host,
                        self._path_layouts(host)[1],
                        self.interpolator,
                        alpha,
                        reduced_motion,
                    ),
                ),
            )
        for vao in layers:
            if vao is not None:
                vao.render()
