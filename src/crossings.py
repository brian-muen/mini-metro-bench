"""GM-09c river-crossing geometry (D-035).

Pure, dependency-light: imports only ``geometry.point`` and reads plain
``(left, top, right, bottom)`` river-band tuples (from a ``MapDefinition``) — no
``pygame``, ``shapely``, ``entity``, or ``mediator`` — so it is import-safe for
every headless/RL path and consumed one-way by the mediator, the route-edit gate,
and the renderer.

A crossing is counted on a path's CENTERLINE (consecutive ``station.position``
pairs plus the loop closure), never the lane-offset ``PathSegment`` geometry,
which is ``path_order``-dependent and ``round()``-quantized (non-deterministic
w.r.t. the logical route). So a line's crossing count depends only on its own
stations, and ``available_tunnels`` derived from it needs no snapshot state.

Under ``line_geometry == "octilinear"`` the centerline of a hop is its sharp
octilinear legs (``line_geometry.centerline``) rather than the straight chord, so
a crossing is counted on the legs the line is actually drawn and driven along. A
bend that lies inside a band continues one traverse, so it is charged once.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence

from bend_order import GEOMETRY as ROUTED
from bend_order import line_corners
from geometry.point import Point
from line_geometry import centerline_legs
from line_shapes import centerline_min_leg, is_bent

Band = tuple[float, float, float, float]
# A closed water polygon from city data, as (x, y) vertices.
Polygon = tuple[tuple[float, float], ...]
# Water is either kind: a river band (``MapDefinition.rivers``) or a polygon
# (``MapDefinition.water``).
Obstacle = Band | Polygon
_EPSILON = 1e-9


def water_obstacles(map_definition: object) -> tuple[Obstacle, ...]:
    """Every water obstacle a map charges crossings for: bands, then polygons."""
    rivers = getattr(map_definition, "rivers", ()) or ()
    water = getattr(map_definition, "water", ()) or ()
    return tuple(rivers) + tuple(water)


def _is_polygon(obstacle: Obstacle) -> bool:
    return bool(obstacle) and not isinstance(obstacle[0], (int, float))


def _strictly_inside_polygon(x: float, y: float, polygon: Polygon) -> bool:
    """Even-odd ray test; a point on the boundary is not inside."""
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if (
            abs(cross) <= _EPSILON
            and min(x1, x2) - _EPSILON <= x <= max(x1, x2) + _EPSILON
            and min(y1, y2) - _EPSILON <= y <= max(y1, y2) + _EPSILON
        ):
            return False
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def segment_polygon_entries(start: Point, end: Point, polygon: Polygon) -> list[Point]:
    """Each point where start→end enters the STRICT interior of ``polygon``.

    The segment is cut at every edge it crosses; a piece whose midpoint is strictly
    inside is in the water, and touching pieces merge into one traverse. A traverse
    that begins at ``start`` (the segment starts in the water: an octilinear bend
    continuing the previous leg's traverse) is not a new entry. Like a band, a
    graze or a run along an edge is dry.
    """
    ax, ay = float(start.left), float(start.top)
    dx, dy = float(end.left) - ax, float(end.top) - ay
    cuts = {0.0, 1.0}
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        ex, ey = x2 - x1, y2 - y1
        denominator = dx * ey - dy * ex
        if abs(denominator) <= _EPSILON:
            continue  # parallel: an along-edge run is dry, decided by midpoints
        t = ((x1 - ax) * ey - (y1 - ay) * ex) / denominator
        u = ((x1 - ax) * dy - (y1 - ay) * dx) / denominator
        if 0.0 < t < 1.0 and -_EPSILON <= u <= 1.0 + _EPSILON:
            cuts.add(t)
    ordered = sorted(cuts)
    entries: list[Point] = []
    wet = False
    for t0, t1 in zip(ordered, ordered[1:]):
        mid = 0.5 * (t0 + t1)
        inside = _strictly_inside_polygon(ax + mid * dx, ay + mid * dy, polygon)
        if inside and not wet and t0 > 0.0:
            entries.append(Point(round(ax + t0 * dx), round(ay + t0 * dy)))
        wet = inside
    return entries


def _entries(start: Point, end: Point, obstacle: Obstacle) -> list[Point]:
    if _is_polygon(obstacle):
        return segment_polygon_entries(start, end, obstacle)
    point = segment_crosses_band(start, end, obstacle)
    return [] if point is None else [point]


def segment_crosses_band(start: Point, end: Point, band: Band) -> Point | None:
    """Return the ENTRY point where segment start→end first enters the STRICT
    INTERIOR of the axis-aligned ``band`` (Liang-Barsky), or None if it does not.

    STRICT-interior semantics: a segment must actually pass through the band's
    interior to count. A mere grazing touch (a zero-length overlap at a corner) and
    a positive-length overlap that only runs ALONG an edge (collinear with a band
    side) both count as ZERO -- the latter is reachable on the LAKE map, whose
    vertical water edges sit at integer x with no x-erosion of the top/bottom banks,
    so a line between two stations on that exact edge lies on dry land, not in the
    water (review Codex/harness; this supersedes GM-09c's deferral). The test: the
    MIDPOINT of the in-band overlap must be strictly inside the rectangle. A genuine
    crossing's overlap midpoint is interior; an edge-collinear overlap's midpoint is
    on the edge. The returned ENTRY point (for the portal marker) is unchanged for a
    genuine crossing; RIVER/DELTA never place a centerline on an edge, so their
    counts are unaffected."""
    left, top, right, bottom = band
    ax, ay = float(start.left), float(start.top)
    dx, dy = float(end.left) - ax, float(end.top) - ay
    t_enter, t_exit = 0.0, 1.0
    for p, q in (
        (-dx, ax - left),
        (dx, right - ax),
        (-dy, ay - top),
        (dy, bottom - ay),
    ):
        if p == 0.0:
            if q < 0.0:
                return None  # parallel to this edge and wholly outside it
        else:
            r = q / p
            if p < 0.0:
                if r > t_exit:
                    return None
                t_enter = max(t_enter, r)
            else:
                if r < t_enter:
                    return None
                t_exit = min(t_exit, r)
    if t_enter >= t_exit:
        # Empty overlap (miss) or a zero-length grazing touch -> not a crossing.
        return None
    # Strict interior: the overlap's midpoint must be strictly inside, so a segment
    # running ALONG an edge (midpoint on the boundary) is not charged a crossing.
    t_mid = 0.5 * (t_enter + t_exit)
    mid_x, mid_y = ax + t_mid * dx, ay + t_mid * dy
    if not (left < mid_x < right and top < mid_y < bottom):
        return None
    return Point(round(ax + t_enter * dx), round(ay + t_enter * dy))


def _centerline_segments(
    positions: Sequence[Point], is_looped: bool
) -> list[tuple[Point, Point]]:
    segments = [(positions[i], positions[i + 1]) for i in range(len(positions) - 1)]
    # The loop closure adds a NEW segment only for 3+ stations; a 2-station loop's
    # closure RETRACES the single segment, so counting it would double-charge one
    # physical crossing (review Codex).
    if is_looped and len(positions) >= 3:
        segments.append((positions[-1], positions[0]))
    return segments


def _strictly_inside(point: tuple[float, float], band: Band) -> bool:
    left, top, right, bottom = band
    return left < point[0] < right and top < point[1] < bottom


def _octilinear_crossings(
    positions: Sequence[Point],
    is_looped: bool,
    rivers: Sequence[Obstacle],
    line_geometry: str,
    corners: Sequence | None = None,
) -> tuple[Point, ...]:
    points = [(p.left, p.top) for p in positions]
    if corners is not None:
        ends = list(zip(points, points[1:]))
        if is_looped and len(points) >= 3:
            ends.append((points[-1], points[0]))
        hops = [
            (a, b) if corner is None else (a, tuple(corner), b)
            for (a, b), corner in zip(ends, corners)
        ]
    else:
        hops = centerline_legs(points, is_looped, centerline_min_leg(line_geometry))
    crossings: list[Point] = []
    for hop in hops:
        for obstacle in rivers:
            polygon = _is_polygon(obstacle)
            for index in range(len(hop) - 1):
                if not polygon and index > 0 and _strictly_inside(hop[index], obstacle):
                    continue  # the previous leg ended inside: same traverse
                # A polygon leg that starts inside continues the same traverse
                # itself (segment_polygon_entries skips a traverse from its start).
                crossings.extend(
                    _entries(Point(*hop[index]), Point(*hop[index + 1]), obstacle)
                )
    return tuple(crossings)


def path_crossings(
    positions: Sequence[Point],
    is_looped: bool,
    rivers: Sequence[Obstacle],
    line_geometry: str = "straight",
    corners: Sequence | None = None,
) -> tuple[Point, ...]:
    """Every water entry point on the path's centerline (one per crossing), for
    river bands and water polygons alike. ``corners`` are an "original-routed"
    line's configured hop corners (``bend_order``)."""
    if not rivers or len(positions) < 2:
        return ()
    if is_bent(line_geometry):
        return _octilinear_crossings(
            positions, is_looped, rivers, line_geometry, corners
        )
    crossings: list[Point] = []
    for start, end in _centerline_segments(positions, is_looped):
        for obstacle in rivers:
            crossings.extend(_entries(start, end, obstacle))
    return tuple(crossings)


def within_tunnel_budget(
    host: object, stations: Sequence, is_looped: bool, *, exclude: object = None
) -> bool:
    """The single route-edit gate for both creation and reroute (GM-09c).

    Would a line over ``stations`` (looped or not) fit ``host``'s finite tunnel
    budget? Counts the CANDIDATE line's crossings plus every committed line's
    crossings EXCEPT ``exclude`` (the draft being finished or the line being
    rerouted) and any line still being drafted. A None budget (CLASSIC, or any map
    without rivers) is always within budget. Read-only, so a rejected edit mutates
    nothing; ``available_tunnels`` is derived, so a later removal/reroute refunds
    for free. Reads the host by duck-typed ``getattr`` so this module imports no
    gameplay code and stays import-safe for every headless/RL path. The budget and
    the rivers come from the SAME ``map_definition`` (not a cached ``num_tunnels``
    field), so a swapped map or a host without that field can never fail open on a
    finite map (review Codex).
    """
    map_definition = getattr(host, "map_definition", None)
    num_tunnels = getattr(map_definition, "tunnel_budget", None)
    if num_tunnels is None:
        return True
    # A ruleset may replace the map's starting budget (mm-current-2: 3 on any water map).
    ruleset = getattr(host, "ruleset", None)
    if ruleset is not None:
        num_tunnels = ruleset.tunnels_for_map(num_tunnels)
    # GM-10h: this gate reads the map budget DIRECTLY (not mediator.num_tunnels), so a
    # persisted TUNNEL upgrade must be folded in HERE too, or the bonus would show in
    # the observation/legality yet never let the player build the extra crossing. On an
    # unbounded map (budget None, above) the bonus is moot -- a nonzero one is rejected
    # at save/load. getattr keeps this import-safe for a host without the field.
    num_tunnels += getattr(host, "tunnel_bonus", 0)
    rivers = water_obstacles(map_definition)
    if not rivers:
        return True
    geometry = getattr(host, "line_geometry", "straight")
    corners = None
    if geometry == ROUTED:
        corners = candidate_corners(host, stations, is_looped, exclude)
    candidate = len(
        path_crossings(
            [s.position for s in stations], is_looped, rivers, geometry, corners
        )
    )
    others = sum(
        len(
            path_crossings(
                [s.position for s in path.stations],
                path.is_looped,
                rivers,
                getattr(path, "line_geometry", geometry),
                routed_corners(path),
            )
        )
        for path in getattr(host, "paths", ())
        if path is not exclude and not getattr(path, "is_being_created", False)
    )
    return candidate + others <= num_tunnels


def routed_corners(path: object) -> list | None:
    """An "original-routed" line's configured hop corners, else None."""

    if getattr(path, "line_geometry", None) != ROUTED:
        return None
    return [segment.corner for segment in path.path_segments]


def bend_context(host: object, path: object) -> Callable[[], tuple]:
    """What ``bend_order`` ranks ``path``'s new hops by: a tunnel test for a shape,
    and every other committed line's legs. Holds ``host`` weakly."""

    ref = weakref.ref(host)

    def context() -> tuple:
        live = ref()
        if live is None:
            return None, ()
        rivers = water_obstacles(getattr(live, "map_definition", None))

        def in_water(legs: Sequence) -> bool:
            return any(
                _entries(Point(*legs[i]), Point(*legs[i + 1]), river)
                for i in range(len(legs) - 1)
                for river in rivers
            )

        others = [
            tuple(point.to_tuple() for point in segment.polyline)
            for other in getattr(live, "paths", ())
            if other is not path and not getattr(other, "is_being_created", False)
            for segment in other.path_segments
        ]
        return (in_water if rivers else None), others

    return context


def candidate_corners(
    host: object, stations: Sequence, is_looped: bool, exclude: object = None
) -> list:
    """The hop corners a line over ``stations`` would get: ``exclude``'s configured
    hops kept, new ones ranked against the water and the other lines."""

    in_water, others = bend_context(host, exclude)()
    kept = getattr(exclude, "hop_corners", {}) or {}
    keys = hop_keys(stations, is_looped)
    return line_corners(
        [(s.position.left, s.position.top) for s in stations],
        is_looped,
        in_water=in_water,
        others=others,
        keep=lambda index: kept.get(keys[index], False),
    )


def hop_keys(stations: Sequence, is_looped: bool) -> list[tuple[int, int]]:
    """Each hop's identity, (start station, end station), in line order."""

    keys = [(id(a), id(b)) for a, b in zip(stations, stations[1:])]
    if is_looped and len(stations) >= 3:
        keys.append((id(stations[-1]), id(stations[0])))
    return keys
