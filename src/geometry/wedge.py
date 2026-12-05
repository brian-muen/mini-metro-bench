"""Distinct sector glyph for London's eighth station/destination shape."""

import math

from geometry.point import Point
from geometry.polygon import Polygon
from geometry.type import ShapeType
from type import Color


class Wedge(Polygon):
    def __init__(self, color: Color, size: int) -> None:
        points = [Point(-size, size)]
        points.extend(
            Point(
                round(-size + 2 * size * math.cos(i * math.pi / 24)),
                round(size - 2 * size * math.sin(i * math.pi / 24)),
            )
            for i in range(13)
        )
        super().__init__(ShapeType.WEDGE, color, points)
