"""Render world coordinates without moving gameplay entities or scaling the HUD."""

import math

import pygame

from .terrain_renderer import draw_projected_water
from .theme import active

# World generation is bounded by London's translated nonnegative area envelope.
WORLD_SIZE = (3400, 2700)
# World pixels kept around the view so the downscale filter has neighbours at the edge.
_MARGIN = 2
_canvas = None


def _world_canvas() -> pygame.Surface:
    """One reused world-size surface: allocating 3400 x 2700 every frame cost more
    than drawing on it."""

    global _canvas
    if _canvas is None:
        # Opaque: the background and water are painted on it, so clearing it,
        # shrinking it and copying it onto the frame need no alpha blending.
        _canvas = pygame.Surface(WORLD_SIZE)
    return _canvas


def visible_world_rect(size, left, top, scale) -> pygame.Rect:
    """The part of the world canvas the camera shows on a ``size`` frame."""

    x0 = max(0, math.floor(left) - _MARGIN)
    y0 = max(0, math.floor(top) - _MARGIN)
    x1 = min(WORLD_SIZE[0], math.ceil(left + size[0] / scale) + _MARGIN)
    y1 = min(WORLD_SIZE[1], math.ceil(top + size[1] / scale) + _MARGIN)
    return pygame.Rect(x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def draw_world(surface, state, draw):
    from london_world import camera

    left, top, scale = camera(state)
    # Water reaches past the canvas (the Thames runs off both sides of the map),
    # so it is projected straight onto the frame, under the network.
    draw_projected_water(
        surface, getattr(state, "map_definition", None), left, top, scale
    )
    # Draw at world scale, then shrink, as before, but only the part in view: the
    # clip keeps every blit and fill (the network's whole-world cache among them)
    # to the visible pixels, which is what made the play window stutter.
    view = visible_world_rect(surface.get_size(), left, top, scale)
    if view.width == 0 or view.height == 0:
        return
    canvas = _world_canvas()
    canvas.fill(active().background, view)
    canvas.set_clip(view)
    try:
        # The water under the network, at world scale like everything on the canvas;
        # the frame's own copy above covers whatever lies beyond the canvas.
        draw_projected_water(
            canvas, getattr(state, "map_definition", None), 0.0, 0.0, 1.0
        )
        draw(canvas, state)
    finally:
        canvas.set_clip(None)
    projected = pygame.transform.smoothscale(
        canvas.subsurface(view),
        (max(1, round(view.width * scale)), max(1, round(view.height * scale))),
    )
    surface.blit(
        projected,
        (
            round(view.x * scale) - round(left * scale),
            round(view.y * scale) - round(top * scale),
        ),
    )
