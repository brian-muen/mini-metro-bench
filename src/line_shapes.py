"""The drawn and driven shape of a hop under each bent line geometry.

``line_geometry.LINE_GEOMETRIES`` names the geometries: "straight" hops are offset
chords that their callers build, while "octilinear" and "original" hops are two
octilinear legs with a rounded bend. "octilinear" rounds it with
``line_geometry.lane_polyline`` (``line_bend_setback``, and a hop with a leg under
``line_min_leg`` drawn straight); "original" uses a circular arc
(``original_bend``), where no hop is straightened; "original-routed" is that arc with
ranked selection of which leg comes first (``bend_order``).
"""

from __future__ import annotations

from bend_order import GEOMETRY as ROUTED
from config import line_bend_setback, line_min_leg
from line_geometry import Polyline, Position, lane_polyline
from original_bend import original_lane_polyline

_NO_CORNER = object()


def is_bent(line_geometry: str) -> bool:
    """Whether hops under ``line_geometry`` follow octilinear legs."""

    return line_geometry != "straight"


def centerline_min_leg(line_geometry: str) -> float:
    """The ``min_leg`` below which ``line_geometry.centerline`` draws a hop straight."""

    return line_min_leg if line_geometry == "octilinear" else 0.0


def lane(
    line_geometry: str,
    a: Position,
    b: Position,
    shift: float,
    corner: object = _NO_CORNER,
) -> Polyline:
    """The lane polyline from ``a`` to ``b`` under a bent ``line_geometry``.

    Under "original-routed" ``corner`` is the hop's configured corner (``bend_order``),
    or None for a straight hop; without one the hop is configured from its two
    stations alone, as for a rubber band being drawn.
    """

    if line_geometry == ROUTED:
        if corner is _NO_CORNER:
            from bend_order import choose

            corner = choose(a, b)
        return original_lane_polyline(a, b, shift, corner)
    if line_geometry == "original":
        return original_lane_polyline(a, b, shift)
    if line_geometry == "octilinear":
        return lane_polyline(a, b, shift, line_min_leg, line_bend_setback)
    raise ValueError(
        f"line_geometry {line_geometry!r} has no bent lane; only 'octilinear', "
        "'original' and 'original-routed' hops bend (a 'straight' hop is the offset "
        "chord its caller builds)"
    )
