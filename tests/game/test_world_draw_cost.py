"""The London view draws only what it shows, so the play window keeps up at 60 fps.

Drawing the whole 3400 x 2700 world each frame (a fresh canvas, a world-size network
cache blended pixel by pixel, a full downscale) cost about 17 ms a frame with spikes
past 100 ms; these keep the work bounded by what is on screen.
"""

import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import pygame

from env import MiniMetroEnv
from rendering import world_camera
from rendering.game_renderer import GameRenderer
from rendering.network_renderer import NetworkRenderer


def _london():
    env = MiniMetroEnv(rules_preset="mm-current-12", dt_ms=16)
    env.reset(seed=0)
    env.mediator.tunnel_bonus = 10
    env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
    return env.mediator


class WorldDrawCostTest(unittest.TestCase):
    def test_the_network_cache_covers_only_its_lines(self):
        mediator = _london()
        renderer = NetworkRenderer()
        renderer.draw(pygame.Surface(world_camera.WORLD_SIZE), mediator.paths)
        width, height = renderer._cache_surface.get_size()
        xs = [s.position.left for s in mediator.stations]
        ys = [s.position.top for s in mediator.stations]
        self.assertLess(width, max(xs) - min(xs) + 200)
        self.assertLess(height, max(ys) - min(ys) + 200)

    def test_the_camera_reuses_one_canvas_and_draws_only_the_view(self):
        mediator = _london()
        renderer = GameRenderer()
        frame = pygame.Surface((1920, 1080))
        clips = []
        original = renderer._draw_world

        def spy(canvas, state, alpha, reduced_motion):
            clips.append((id(canvas), canvas.get_clip()))
            return original(canvas, state, alpha, reduced_motion)

        renderer._draw_world = spy
        renderer.draw(frame, mediator)
        renderer.draw(frame, mediator)
        self.assertEqual(clips[0][0], clips[1][0])  # the same world canvas
        clip = clips[0][1]
        world = pygame.Rect((0, 0), world_camera.WORLD_SIZE)
        self.assertTrue(world.contains(clip))
        self.assertLess(clip.width * clip.height, world.width * world.height)


if __name__ == "__main__":
    unittest.main()
