"""Circular bends for ``line_geometry == "original"`` (``mm-current-8``).

A hop's two octilinear legs meet in a circular arc tangent to both. The radius is 24 game units
plus 12 per lane slot on the outside of the turn (so parallel lanes bend
concentrically), scaled by ``lateral / 22.173107`` when the lane's sideways offset
between its two ends is smaller than that. The bend is left sharp when that radius
is at most one game unit, and the arc is approximated by 4 chords. No
hop collapses to a straight chord the way ``line_min_leg`` does under "octilinear".

The constants below scale world units by 30/36 (a 36-unit station becomes
30 px, and a 12-unit lane step becomes 10 px). They define
the "original" geometry, so they live here rather than in ``config.py``: a different
value would be a new geometry name, as a new rule is a new preset.

Two approximations account for the lack of platform layout:
the bend vertex comes from the same mitred offset ``lane_polyline`` uses, and an arc
whose tangent would run past either lane end is shrunk to fit, so a train never
doubles back. An inner lane whose mitre folds a leg back on itself is one straight
chord.
"""

from __future__ import annotations

import math

from line_geometry import Polyline, Position, _canonical, _canonical_centerline, _unit

_UNIT = 30 / 36
CORNER_RADIUS = 24 * _UNIT
FULL_RADIUS_LATERAL = 22.173107 * _UNIT
MIN_ARC_RADIUS = 1 * _UNIT
ARC_SEGMENTS = 4
_TAN_EIGHTH_TURN = math.tan(math.pi / 8)


def _offset(point: Position, normal: Position, shift: float) -> Position:
    return (point[0] + normal[0] * shift, point[1] + normal[1] * shift)


def _bend(
    first: Position,
    corner: Position,
    last: Position,
    leg_in: Position,
    leg_out: Position,
    normal_in: Position,
    shift: float,
) -> Polyline | None:
    """The vertices replacing ``corner``, or None if the lane folds back.

    ``leg_in``/``leg_out`` are the centerline's leg directions and ``normal_in``
    the incoming leg's lane normal, the one ``shift`` is measured along.
    """

    length_in = (corner[0] - first[0]) * leg_in[0] + (corner[1] - first[1]) * leg_in[1]
    length_out = (last[0] - corner[0]) * leg_out[0] + (last[1] - corner[1]) * leg_out[1]
    if length_in <= 0 or length_out <= 0:
        return None
    side = 1.0 if leg_in[0] * leg_out[1] - leg_in[1] * leg_out[0] > 0 else -1.0
    # Unit vector from the incoming leg toward the arc centre.
    inward = (-leg_in[1] * side, leg_in[0] * side)
    radius = CORNER_RADIUS - shift * (
        normal_in[0] * inward[0] + normal_in[1] * inward[1]
    )
    lateral = abs((last[0] - first[0]) * inward[0] + (last[1] - first[1]) * inward[1])
    if lateral < FULL_RADIUS_LATERAL:
        radius *= lateral / FULL_RADIUS_LATERAL
    tangent = min(radius * _TAN_EIGHTH_TURN, length_in, length_out)
    radius = tangent / _TAN_EIGHTH_TURN
    if radius <= MIN_ARC_RADIUS:
        return (corner,)
    arc_start = (corner[0] - leg_in[0] * tangent, corner[1] - leg_in[1] * tangent)
    arc_end = (corner[0] + leg_out[0] * tangent, corner[1] + leg_out[1] * tangent)
    centre = (arc_start[0] + inward[0] * radius, arc_start[1] + inward[1] * radius)
    angle = math.atan2(arc_start[1] - centre[1], arc_start[0] - centre[0])
    step = side * (math.pi / 4) / ARC_SEGMENTS
    inner = tuple(
        (
            centre[0] + radius * math.cos(angle + step * index),
            centre[1] + radius * math.sin(angle + step * index),
        )
        for index in range(1, ARC_SEGMENTS)
    )
    # An arc shrunk to a whole leg starts (or ends) on the lane end itself.
    head = () if tangent == length_in else (arc_start,)
    tail = () if tangent == length_out else (arc_end,)
    return (*head, *inner, *tail)


_CANONICAL = object()


def original_lane_polyline(
    a: Position, b: Position, shift: float, corner: object = _CANONICAL
) -> Polyline:
    """The "original" lane from ``a`` to ``b``, offset sideways by ``shift``.

    Same vertices as ``line_geometry.lane_polyline`` at its ends and its mitred
    corner, and the same reversal rule (``b -> a`` is ``a -> b`` reversed); only
    the bend between the legs differs. ``corner`` names the hop's sharp corner
    (``bend_order``; None for one straight leg) instead of the axis-leg-at-the-
    leftmost-station rule.
    """

    start, end, flipped = _canonical(a, b)
    if corner is _CANONICAL:
        sharp = _canonical_centerline(start, end, 0.0)
    else:
        sharp = (start, end) if corner is None else (start, corner, end)
    if len(sharp) == 2:
        u = _unit(start, end)
        normal = (-u[1], u[0])
        lane: Polyline = (_offset(start, normal, shift), _offset(end, normal, shift))
    else:
        u1, u2 = _unit(sharp[0], sharp[1]), _unit(sharp[1], sharp[2])
        n1, n2 = (-u1[1], u1[0]), (-u2[1], u2[0])
        mitre = shift / (1 + n1[0] * n2[0] + n1[1] * n2[1])
        first = _offset(start, n1, shift)
        corner = (
            sharp[1][0] + (n1[0] + n2[0]) * mitre,
            sharp[1][1] + (n1[1] + n2[1]) * mitre,
        )
        last = _offset(end, n2, shift)
        bend = _bend(first, corner, last, u1, u2, n1, shift)
        lane = (first, last) if bend is None else (first, *bend, last)
    return tuple(reversed(lane)) if flipped else lane
