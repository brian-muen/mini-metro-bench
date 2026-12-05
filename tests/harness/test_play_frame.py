"""Frames for people watching a run (``render_play_frame``) leave out the bottom
toolbar; the agent's own screenshots (``render_frame``) keep it."""

from __future__ import annotations

import io
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from harness.frame import play_renderer, render_frame, render_play_frame
from src.env import MiniMetroEnv

SIZE = (1280, 720)


def _image(png: bytes) -> pygame.Surface:
    return pygame.image.load(io.BytesIO(png), "frame.png")


def _bottom_colours(image: pygame.Surface) -> set:
    width, height = image.get_size()
    return {
        tuple(image.get_at((x, y)))[:3]
        for y in range(height - 70, height - 10)
        for x in range(0, width, 4)
    }


class PlayFrameToolbarTest(unittest.TestCase):
    def setUp(self):
        pygame.init()
        env = MiniMetroEnv(rules_preset="mini-metro-env")
        env.reset(seed=3)
        self.mediator = env.mediator

    def test_the_watch_renderer_has_the_toolbar_off(self):
        self.assertFalse(play_renderer().toolbar)

    def test_a_watch_frame_has_no_toolbar_row(self):
        image = _image(render_play_frame(self.mediator, size=SIZE))
        background = tuple(image.get_at((5, 5)))[:3]
        self.assertEqual(
            _bottom_colours(image),
            {background},
            "the bottom of a watch frame should be bare background, no toolbar",
        )

    def test_the_agent_screenshot_keeps_the_toolbar(self):
        image = _image(render_frame(self.mediator, size=SIZE, labels=False))
        self.assertGreater(len(_bottom_colours(image)), 1)


if __name__ == "__main__":
    unittest.main()
