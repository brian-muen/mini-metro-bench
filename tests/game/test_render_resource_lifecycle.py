"""A reused renderer must survive another play window closing pygame fonts."""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pygame

from rendering.resources import LazyRenderResources


class RenderResourceLifecycleTest(unittest.TestCase):
    def test_cached_fonts_recover_after_font_module_restarts(self):
        resources = LazyRenderResources()
        first = resources.font(None, 24)
        expected = first.render("Metro", True, (0, 0, 0)).get_size()
        pygame.font.quit()
        pygame.font.init()
        second = resources.font(None, 24)
        self.assertEqual(second.render("Metro", True, (0, 0, 0)).get_size(), expected)
        self.assertIsNot(first, second)

    def test_warmed_vlm_labels_recover_after_a_window_closes(self):
        from env import MiniMetroEnv
        from harness.frame import render_frame

        host = MiniMetroEnv(rules_preset="mm-current-6").mediator
        before = render_frame(host)
        pygame.quit()
        pygame.init()
        self.assertEqual(before, render_frame(host))
