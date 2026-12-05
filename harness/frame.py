"""Render the player view with station index labels for a VLM."""

from __future__ import annotations

import io
from typing import Any

import pygame

from config import screen_color, screen_height, screen_width
from rendering.game_renderer import GameRenderer
from rendering.theme import theme_for

DEFAULT_FRAME_SIZE = (1280, 720)
_LABEL_TEXT_COLOR = (255, 255, 255)
_LABEL_BOX_COLOR = (200, 30, 30)
# The label's bottom-right corner sits up-left of the station centre, clear of
# the waiting-passenger row the renderer draws to the station's right.
_LABEL_OFFSET = (-16, -16)

_renderer: GameRenderer | None = None
_play_renderer: GameRenderer | None = None
_font: pygame.font.Font | None = None


def _shared_renderer() -> GameRenderer:
    global _renderer
    if _renderer is None:
        _renderer = GameRenderer()
    return _renderer


def _label_font() -> pygame.font.Font:
    global _font
    if _font is not None:
        try:
            _font.size("")
            return _font
        except pygame.error:
            _font = None
    if not pygame.font.get_init():
        pygame.font.init()
    _font = pygame.font.Font(None, 40)
    return _font


def _draw_station_labels(surface: pygame.Surface, mediator: Any) -> None:
    font = _label_font()
    for index, station in enumerate(mediator.stations):
        text = font.render(f"S{index}", True, _LABEL_TEXT_COLOR)
        box = text.get_rect()
        x, y = station.position.left, station.position.top
        if getattr(getattr(mediator, "map_definition", None), "world_layout", False):
            from london_world import camera

            left, top, scale = camera(mediator)
            x, y = (x - left) * scale, (y - top) * scale
        box.bottomright = (int(x) + _LABEL_OFFSET[0], int(y) + _LABEL_OFFSET[1])
        pygame.draw.rect(surface, _LABEL_BOX_COLOR, box.inflate(6, 2), border_radius=3)
        surface.blit(text, box)


def render_frame(
    mediator: Any, size: tuple[int, int] = DEFAULT_FRAME_SIZE, labels: bool = True
) -> bytes:
    """Return a PNG of the canonical player view, scaled to ``size``, with each
    station tagged ``S<index>`` matching the indices actions use (unless
    ``labels`` is False, as for the frames a run saves for people to watch)."""

    canvas = pygame.Surface((screen_width, screen_height))
    canvas.fill(screen_color)
    _shared_renderer().draw(canvas, mediator, alpha=1.0)
    if labels:
        _draw_station_labels(canvas, mediator)
    scaled = pygame.transform.smoothscale(canvas, size)
    buffer = io.BytesIO()
    pygame.image.save(scaled, buffer, "frame.png")
    return buffer.getvalue()


def play_renderer() -> GameRenderer:
    """A renderer for frames people watch: the repo's own HUD without the toolbar."""

    renderer = GameRenderer()
    # Frames people watch leave out the bottom toolbar (line buttons and the
    # locomotive, carriage and tunnel counters); the agent's screenshots keep it.
    renderer.toolbar = False
    return renderer


def draw_play_view(
    canvas: pygame.Surface,
    mediator: Any,
    renderer: GameRenderer,
    alpha: float = 1.0,
) -> None:
    """Draw ``mediator`` onto ``canvas`` (screen size) as the play window does.

    The window also places the toolbar buttons' click areas; drawing does not need
    them, and moving them would change the live game's own buttons, so this does not.

    The world (water, lines, stations, trains) is drawn on the GPU
    (``rendering.gpu.offscreen``), under this renderer's HUD; a map with
    water bands, or a machine with no OpenGL, keeps the software world."""

    from rendering.gpu.offscreen import world_layer

    canvas.fill(theme_for(mediator.map_definition).background)
    renderer.draw(canvas, mediator, alpha=alpha, world=world_layer(renderer, mediator))


def render_play_frame(
    mediator: Any, size: tuple[int, int] = DEFAULT_FRAME_SIZE
) -> bytes:
    """A PNG of ``mediator`` in the play window's look, for people watching a run back.
    The agent's own screenshots stay ``render_frame``."""

    global _play_renderer
    if _play_renderer is None:
        _play_renderer = play_renderer()
    canvas = pygame.Surface((screen_width, screen_height))
    draw_play_view(canvas, mediator, _play_renderer)
    scaled = pygame.transform.smoothscale(canvas, size)
    buffer = io.BytesIO()
    pygame.image.save(scaled, buffer, "frame.png")
    return buffer.getvalue()
