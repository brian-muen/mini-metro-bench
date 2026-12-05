"""``GameRenderer.toolbar``: off, the bottom toolbar (line buttons and the
locomotive, carriage and tunnel counters) is not drawn; the top-right HUD still is."""

from __future__ import annotations

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

from mediator import Mediator
from rendering.game_renderer import GameRenderer
from rendering.theme import theme_for

SIZE = (1920, 1080)


def _frame(toolbar: bool) -> pygame.Surface:
    pygame.init()
    mediator = Mediator(seed=0)
    renderer = GameRenderer()
    renderer.toolbar = toolbar
    canvas = pygame.Surface(SIZE)
    canvas.fill(theme_for(mediator.map_definition).background)
    renderer.draw(canvas, mediator)
    return canvas


def _band(canvas: pygame.Surface, top: int, bottom: int) -> set:
    return {
        tuple(canvas.get_at((x, y)))[:3]
        for y in range(top, bottom)
        for x in range(0, SIZE[0], 4)
    }


class ToolbarToggleTest(unittest.TestCase):
    def test_the_toolbar_is_drawn_by_default_and_skipped_when_off(self):
        on, off = _frame(True), _frame(False)
        y = SIZE[1] - 60
        band = (y - 30, min(SIZE[1], y + 30))
        background = tuple(off.get_at((5, SIZE[1] - 5)))[:3]
        self.assertGreater(len(_band(on, *band)), 1, "the toolbar row should be drawn")
        self.assertEqual(
            _band(off, *band),
            {background},
            "with toolbar=False the toolbar row should be bare background",
        )

    def test_the_top_right_hud_stays_without_the_toolbar(self):
        on, off = _frame(True), _frame(False)
        top_right = (SIZE[0] - 400, 0, 400, 240)
        self.assertEqual(
            pygame.image.tobytes(on.subsurface(top_right), "RGB"),
            pygame.image.tobytes(off.subsurface(top_right), "RGB"),
        )


if __name__ == "__main__":
    unittest.main()
