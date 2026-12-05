"""Triangle meshes with a one-pixel alpha fringe.

Each fill and stroke is anti-aliased with an alpha fringe: a strip of triangles
along each outer edge fading from the shape's colour to transparent. The shader
keeps its width at one device pixel (1 / the node's scale) at any
zoom. Here each vertex is ``(x, y, fx, fy, r, g, b, a)``: a position in world units, a
fringe direction (zero on the shape itself, the outward unit normal on a fringe's outer
edge, pushed out by the shader) and a colour with alpha in 0..1.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

Point = tuple[float, float]
Colour = tuple[float, float, float, float]
FLOATS = 8


def _unit(x: float, y: float) -> Point:
    length = math.hypot(x, y)
    return (0.0, 0.0) if length == 0 else (x / length, y / length)


def _left(a: Point, b: Point) -> Point:
    """The unit normal to the left of the direction a -> b (y down: screen left)."""

    dx, dy = _unit(b[0] - a[0], b[1] - a[1])
    return (dy, -dx)


def _dedupe(points: Sequence[Point], closed: bool) -> list[Point]:
    out: list[Point] = []
    for p in points:
        if not out or math.dist(p, out[-1]) > 1e-9:
            out.append((float(p[0]), float(p[1])))
    if closed and len(out) > 1 and math.dist(out[0], out[-1]) <= 1e-9:
        out.pop()
    return out


def _vertex_normals(points: list[Point], closed: bool) -> list[tuple[Point, float]]:
    """Each vertex's miter direction (left side) and miter length, clamped."""

    n = len(points)
    out = []
    for i in range(n):
        prev_i, next_i = i - 1, i + 1
        if closed:
            prev_i %= n
            next_i %= n
        normals = []
        if prev_i >= 0:
            normals.append(_left(points[prev_i], points[i]))
        if next_i < n:
            normals.append(_left(points[i], points[next_i]))
        mx, my = _unit(sum(v[0] for v in normals), sum(v[1] for v in normals))
        if (mx, my) == (0.0, 0.0):
            mx, my = normals[0]
        cos_half = mx * normals[0][0] + my * normals[0][1]
        out.append(((mx, my), min(1.0 / max(cos_half, 1e-3), 4.0)))
    return out


def _tri(buffer: list, a, b, c) -> None:
    buffer.extend((a, b, c))


def _fringe(buffer: list, rail: list[Point], outward: list[Point], colour, closed):
    """A one-pixel fade outward from ``rail`` (shader-scaled), opaque to clear."""

    r, g, b, a = colour
    count = len(rail)
    pairs = range(count if closed else count - 1)
    for i in pairs:
        j = (i + 1) % count
        inner_i = (*rail[i], 0.0, 0.0, r, g, b, a)
        inner_j = (*rail[j], 0.0, 0.0, r, g, b, a)
        outer_i = (*rail[i], *outward[i], r, g, b, 0.0)
        outer_j = (*rail[j], *outward[j], r, g, b, 0.0)
        _tri(buffer, inner_i, outer_i, outer_j)
        _tri(buffer, inner_i, outer_j, inner_j)


def fill_polygon(points: Sequence[Point], colour: Colour) -> np.ndarray:
    """A filled (possibly concave) polygon with an outward fringe on every ring."""

    import shapely
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.polygon import orient

    ring = _dedupe(points, closed=True)
    if len(ring) < 3:
        return np.zeros((0, FLOATS), dtype="f4")
    shape = Polygon(ring)
    if not shape.is_valid:
        shape = shape.buffer(0)  # repair self-intersections
    parts = shape.geoms if isinstance(shape, MultiPolygon) else [shape]
    parts = [part for part in parts if isinstance(part, Polygon) and part.area > 0]
    r, g, b, a = colour
    buffer: list = []
    for part in parts:
        # Exterior anticlockwise and holes clockwise (y up), so every ring's left
        # normal points away from the filled area: out of the shape, into a hole.
        part = orient(part, sign=1.0)
        for triangle in shapely.constrained_delaunay_triangles(part).geoms:
            for x, y in list(triangle.exterior.coords)[:3]:
                buffer.append((x, y, 0.0, 0.0, r, g, b, a))
        for boundary in (part.exterior, *part.interiors):
            rail = _dedupe(list(boundary.coords), closed=True)
            normals = _vertex_normals(rail, closed=True)
            outward = [(n[0] * k, n[1] * k) for n, k in normals]
            _fringe(buffer, rail, outward, colour, closed=True)
    return np.array(buffer, dtype="f4").reshape(-1, FLOATS)


def stroke_polyline(
    points: Sequence[Point],
    width: float,
    colour: Colour,
    *,
    closed: bool = False,
    round_caps: bool = True,
    cap_segments: int = 10,
) -> np.ndarray:
    """A ``width``-wide stroke along ``points`` with a fringe on both edges."""

    line = _dedupe(points, closed)
    if len(line) < 2:
        return np.zeros((0, FLOATS), dtype="f4")
    half = width / 2
    r, g, b, a = colour
    normals = _vertex_normals(line, closed)
    left = [
        (p[0] + n[0] * half * k, p[1] + n[1] * half * k)
        for p, (n, k) in zip(line, normals)
    ]
    right = [
        (p[0] - n[0] * half * k, p[1] - n[1] * half * k)
        for p, (n, k) in zip(line, normals)
    ]
    buffer: list = []
    count = len(line)
    for i in range(count if closed else count - 1):
        j = (i + 1) % count
        li, lj = (*left[i], 0.0, 0.0, r, g, b, a), (*left[j], 0.0, 0.0, r, g, b, a)
        ri, rj = (*right[i], 0.0, 0.0, r, g, b, a), (*right[j], 0.0, 0.0, r, g, b, a)
        _tri(buffer, li, ri, rj)
        _tri(buffer, li, rj, lj)
    _fringe(buffer, left, [(n[0] * k, n[1] * k) for n, k in normals], colour, closed)
    _fringe(buffer, right, [(-n[0] * k, -n[1] * k) for n, k in normals], colour, closed)
    if round_caps and not closed:
        for end, toward in ((line[0], line[1]), (line[-1], line[-2])):
            _cap(buffer, end, toward, half, colour, cap_segments)
    return np.array(buffer, dtype="f4")


def _cap(buffer, end: Point, toward: Point, half: float, colour, segments: int):
    """A half-disc closing the stroke at ``end``, fringed on its rim."""

    r, g, b, a = colour
    away = _unit(end[0] - toward[0], end[1] - toward[1])
    base = math.atan2(away[1], away[0])
    rim, outward = [], []
    for k in range(segments + 1):
        angle = base - math.pi / 2 + math.pi * k / segments
        direction = (math.cos(angle), math.sin(angle))
        rim.append((end[0] + direction[0] * half, end[1] + direction[1] * half))
        outward.append(direction)
    centre = (*end, 0.0, 0.0, r, g, b, a)
    for k in range(segments):
        _tri(
            buffer,
            centre,
            (*rim[k], 0.0, 0.0, r, g, b, a),
            (*rim[k + 1], 0.0, 0.0, r, g, b, a),
        )
    _fringe(buffer, rim, outward, colour, closed=False)


def circle_points(centre: Point, radius: float, segments: int = 48) -> list[Point]:
    """``segments`` points round a circle, clockwise on screen from the top."""

    return [
        (
            centre[0] + radius * math.cos(-math.pi / 2 + 2 * math.pi * k / segments),
            centre[1] + radius * math.sin(-math.pi / 2 + 2 * math.pi * k / segments),
        )
        for k in range(segments)
    ]


def fill_fan(points: Sequence[Point], colour: Colour) -> np.ndarray:
    """A polygon triangulated as a fan from its first point, fringed on every edge.

    Cheaper than ``fill_polygon`` (no shapely), for shapes whose first point sees
    every other: any convex polygon, or a wedge given apex first.
    """

    ring = _dedupe(points, closed=True)
    if len(ring) < 3:
        return np.zeros((0, FLOATS), dtype="f4")
    twice_area = sum(
        ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1]
        for i in range(len(ring))
    )
    if abs(twice_area) <= 1e-9:
        return np.zeros((0, FLOATS), dtype="f4")
    if twice_area < 0:
        # Same orientation as ``fill_polygon``'s rings, so left normals point out;
        # reversing keeps the first point first.
        ring = [ring[0], *ring[:0:-1]]
    r, g, b, a = colour
    buffer: list = []
    apex = (*ring[0], 0.0, 0.0, r, g, b, a)
    for i in range(1, len(ring) - 1):
        _tri(
            buffer,
            apex,
            (*ring[i], 0.0, 0.0, r, g, b, a),
            (*ring[i + 1], 0.0, 0.0, r, g, b, a),
        )
    normals = _vertex_normals(ring, closed=True)
    _fringe(buffer, ring, [(n[0] * k, n[1] * k) for n, k in normals], colour, True)
    return np.array(buffer, dtype="f4").reshape(-1, FLOATS)


class Indexed(NamedTuple):
    """A mesh as its distinct vertices and the triangle list indexing them."""

    vertices: np.ndarray
    indices: np.ndarray


def indexed(soup: np.ndarray) -> Indexed:
    """``soup`` (a triangle list) with shared vertices stored once.

    A fringed fill repeats every rim vertex in several triangles; a placed glyph
    is transformed per vertex every frame, so storing each once is a few times
    less work. Triangle order (the painter's order inside a mesh) is kept.
    """

    if not len(soup):
        return Indexed(np.zeros((0, FLOATS), dtype="f4"), np.zeros(0, dtype="u4"))
    vertices, inverse = np.unique(soup, axis=0, return_inverse=True)
    return Indexed(vertices.astype("f4"), inverse.reshape(-1).astype("u4"))


class Placed(NamedTuple):
    """``local`` (an indexed mesh about the origin, usually cached) to be turned
    by ``degrees``, scaled, moved to ``centre`` and recoloured."""

    local: Indexed
    centre: Point
    colour: Colour
    degrees: float = 0.0
    scale: float = 1.0


def place_many(placements: Sequence[Placed]) -> Indexed:
    """Every placement's mesh, in order, transformed in one vectorised pass.

    Positions turn, scale and move; fringe directions only turn (the shader keeps
    them one device pixel wide whatever size a shape is drawn at). The colour
    replaces the local mesh's and its alpha multiplies the local alpha, so a
    fringe still fades out.
    """

    placements = [p for p in placements if len(p.local.indices)]
    if not placements:
        return indexed(np.zeros((0, FLOATS), dtype="f4"))
    local = np.concatenate([p.local.vertices for p in placements])
    counts = np.fromiter(
        (len(p.local.vertices) for p in placements), np.int64, len(placements)
    )
    params = np.array(
        [
            (
                *p.centre,
                math.cos(math.radians(p.degrees)),
                math.sin(math.radians(p.degrees)),
                p.scale,
                *p.colour,
            )
            for p in placements
        ],
        dtype="f4",
    )
    # One contiguous per-vertex array per parameter (a strided column is slower).
    cx, cy, cosine, sine, scale, r, g, b, a = (
        np.repeat(np.ascontiguousarray(column), counts) for column in params.T
    )
    columns = np.ascontiguousarray(local.T)
    x, y, fx, fy, alpha = columns[0], columns[1], columns[2], columns[3], columns[7]
    out = np.empty((FLOATS, len(local)), dtype="f4")
    out[0] = cx + scale * (cosine * x - sine * y)
    out[1] = cy + scale * (sine * x + cosine * y)
    out[2] = cosine * fx - sine * fy
    out[3] = sine * fx + cosine * fy
    out[4], out[5], out[6] = r, g, b
    out[7] = alpha * a
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype("u4")
    index_counts = [len(p.local.indices) for p in placements]
    indices = np.concatenate([p.local.indices for p in placements])
    indices += np.repeat(starts, index_counts)
    return Indexed(out.T.copy(), indices)


def place(
    local: Indexed,
    centre: Point,
    colour: Colour,
    *,
    degrees: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """One placement (``place_many``) as a triangle list."""

    vertices, indices = place_many([Placed(local, centre, colour, degrees, scale)])
    return vertices[indices]


def join(meshes: Sequence[np.ndarray]) -> np.ndarray:
    meshes = [m for m in meshes if len(m)]
    return np.concatenate(meshes) if meshes else np.zeros((0, FLOATS), dtype="f4")
