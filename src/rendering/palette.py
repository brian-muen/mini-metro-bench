"""Render-only colors and sizes for the Mini Metro look.

These values change pixels only: no simulation, hit-testing, or track geometry
reads them, so they live here rather than in the balance ``config`` (the same
split ``terrain_renderer`` uses for water).
"""

from __future__ import annotations

# Dark warm charcoal used for station outlines, waiting passengers, and HUD ink.
INK = (44, 40, 38)
# Interior of a hollow station and of riders drawn on a train body.
STATION_FILL = (255, 255, 255)
RIDER_COLOR = (255, 255, 255)
# Station outline thickness in canonical pixels (stations are 60 px across).
STATION_OUTLINE_WIDTH = 6
# Waiting-passenger glyphs: scale over the passenger shape's own size, the gap
# from the station edge, the spacing between glyphs, and glyphs per row.
PASSENGER_GLYPH_SCALE = 2.0
PASSENGER_GLYPH_GAP = 8
PASSENGER_GLYPH_SPACING = 9
PASSENGER_GLYPHS_PER_ROW = 6
# Rider glyphs inside a train body are slightly smaller than the cell they own.
RIDER_GLYPH_SCALE = 0.9
# Overcrowding timer: a grey wedge that sweeps clockwise around the station on a
# pale warm-grey disc; colour is kept for the lines.
TIMER_COLOR = (148, 144, 138)
TIMER_TRACK_COLOR = (220, 214, 202)
TIMER_RADIUS_FACTOR = 1.75
TIMER_START_FRACTION = 0.25
# Line strokes: thicker than the simulation's ``path_width`` (which stays the
# geometry contract) and capped with a T-shaped terminal handle.
LINE_STROKE_WIDTH = 14
LINE_TERMINAL_STUB = 46
LINE_TERMINAL_BAR = 34
# Supersampling factor for cached antialiased station sprites.
SPRITE_SUPERSAMPLE = 4
# HUD.
HUD_INK = INK
HUD_MUTED = (150, 146, 140)
HUD_ICON_DISC = (170, 166, 160)
HUD_ICON_GLYPH = (255, 255, 255)
HUD_FONT_SIZE = 46
HUD_SMALL_FONT_SIZE = 32
HUD_MARGIN = 32
HUD_CLOCK_RADIUS = 30
# Map colors: cream land and light-blue water.
WATER_COLOR = (163, 200, 232)
# A cohesive line palette. Simulation lines keep their own saturated random hue
# (``path.color``, part of gameplay state); drawing maps that hue to the nearest
# palette entry so lines read like Mini Metro without touching game state.
LINE_PALETTE = (
    (232, 57, 47),  # red
    (243, 146, 0),  # orange
    (240, 196, 0),  # yellow
    (10, 138, 62),  # green
    (0, 154, 160),  # teal
    (47, 79, 168),  # blue
    (178, 60, 176),  # purple
    (234, 96, 150),  # pink
)
# Water crossings: the in-water run is drawn as two thin dashed rails.
CROSSING_DASH = 14
CROSSING_GAP = 9
CROSSING_RAIL_WIDTH = 4
CROSSING_RAIL_OFFSET = 4


def _hue_saturation_value(color: tuple[int, ...]) -> tuple[float, float, float]:
    import colorsys

    red, green, blue = (max(0.0, min(255.0, float(c))) / 255.0 for c in color[:3])
    return colorsys.rgb_to_hsv(red, green, blue)


_PALETTE_HUES = tuple(_hue_saturation_value(color)[0] for color in LINE_PALETTE)


def display_color(color: tuple[int, ...]) -> tuple[int, int, int]:
    """Map a saturated line color to its nearest palette entry by hue.

    Unsaturated or dark colors (greys, ink) pass through unchanged, so only
    line hues are restyled.
    """

    try:
        rgb = tuple(int(round(float(c))) for c in tuple(color)[:3])
    except TypeError, ValueError:
        return color  # type: ignore[return-value]  # not an RGB triple; draw as-is
    if len(rgb) != 3:
        return color  # type: ignore[return-value]
    hue, saturation, value = _hue_saturation_value(rgb)
    if saturation < 0.5 or value < 0.5:
        return rgb  # type: ignore[return-value]
    from .theme import REPO, active

    theme = active()
    palette, hues = (
        (LINE_PALETTE, _PALETTE_HUES)
        if theme is REPO
        else (theme.lines, _theme_hues(theme.lines))
    )
    distances = [min(abs(hue - anchor), 1.0 - abs(hue - anchor)) for anchor in hues]
    return palette[distances.index(min(distances))]


def _theme_hues(lines: tuple[tuple[int, int, int], ...]) -> tuple[float, ...]:
    return tuple(_hue_saturation_value(color)[0] for color in lines)
