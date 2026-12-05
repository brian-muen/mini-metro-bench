"""Line colours drawn from the display palette, so no two lines look alike.

The simulation gives each line a saturated hue and the renderer snaps it to the nearest of
the eight ``rendering.palette.LINE_PALETTE`` entries. With the legacy random hues that
snapping makes two of seven lines the same colour in about three games out of four (it is
rare with four lines). A ruleset with ``palette_line_colors`` (``mm-current-2``, up to
seven lines) instead picks each line's hue AT a palette entry, distinct per line, so the
drawn colours are all different. The palette is read lazily: it is plain data, and this is
the one place the simulation looks at it.
"""

from __future__ import annotations

import colorsys
import random
from typing import Dict

from type import Color
from utils import hue_to_rgb


def _hue(color) -> float:
    return colorsys.rgb_to_hsv(*(channel / 255.0 for channel in color))[0]


def palette_hues() -> list[float]:
    from rendering.palette import LINE_PALETTE

    return [
        colorsys.rgb_to_hsv(*(channel / 255.0 for channel in color))[0]
        for color in LINE_PALETTE
    ]


def palette_path_colors(
    rng: random.Random, count: int, city: str | None = None
) -> Dict[Color, bool]:
    """``count`` simulation line colours (all free), each at a distinct palette hue.

    A ``city`` (``london@1``) gives its lines its theme's colours in
    the theme's order and draws no random numbers.
    """

    if city is not None:
        from rendering.theme import city_theme

        lines = city_theme(city).lines
        if count > len(lines):
            raise ValueError(
                f"city {city!r} has {len(lines)} line colours but the ruleset allows "
                f"{count} lines; lower the ruleset's line_cap to {len(lines)}"
            )
        return {
            hue_to_rgb(_hue(color), saturation=0.6, value=0.9): False
            for color in lines[:count]
        }
    hues = palette_hues()
    if not 0 < count <= len(hues):
        raise ValueError(
            f"cannot give {count} lines distinct palette colours: the display palette "
            f"has {len(hues)}; lower the ruleset's line_cap to {len(hues)} or fewer"
        )
    return {
        hue_to_rgb(hues[index], saturation=0.6, value=0.9): False
        for index in rng.sample(range(len(hues)), count)
    }


def line_colors(host) -> Dict[Color, bool]:
    """The mediator's starting line colours under its ruleset and map."""

    if not host.ruleset.palette_line_colors:
        return host.generate_distinct_path_colors(host.num_paths)
    return palette_path_colors(
        host.context.python_random, host.num_paths, city=host.map_definition.city_data
    )
