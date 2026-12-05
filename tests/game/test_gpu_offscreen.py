"""The GPU world under the software HUD: ``GameRenderer.draw(world=...)`` and
``rendering.gpu.offscreen``. The composite tests skip without an OpenGL context."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

from mediator import Mediator
from rendering.game_renderer import GameRenderer
from rendering.gpu import offscreen
from rendering.layout import build_visual_path
from rendering.network_renderer import NetworkStyle, terminal_handles
from rendering.palette import display_color
from rendering.theme import theme_for

SIZE = (1920, 1080)


def _game() -> Mediator:
    pygame.init()
    mediator = Mediator(seed=0)
    path = mediator.create_path_from_station_indices([0, 1, 2], loop=False)
    mediator.assign_locomotive(path)
    for _ in range(300):
        mediator.increment_time(16)
    return mediator


def _close(actual, expected, tolerance=8) -> bool:
    return all(abs(int(a) - int(b)) <= tolerance for a, b in zip(actual, expected))


class WorldHookTest(unittest.TestCase):
    def test_a_given_world_replaces_the_software_world_under_the_hud(self):
        mediator = _game()
        calls = []

        def world(surface, state, alpha, reduced_motion):
            calls.append((state, alpha, reduced_motion))
            surface.fill((255, 0, 255))

        canvas = pygame.Surface(SIZE)
        GameRenderer().draw(canvas, mediator, alpha=0.25, world=world)
        self.assertEqual(calls, [(mediator, 0.25, False)])
        station = mediator.stations[0].position
        # The station is the software world's; the world given drew magenta there.
        self.assertEqual(
            tuple(canvas.get_at((int(station.left), int(station.top))))[:3],
            (255, 0, 255),
        )

    def test_water_band_maps_keep_the_software_world(self):
        bands = SimpleNamespace(map_definition=SimpleNamespace(rivers=((0, 0, 9, 9),)))
        self.assertFalse(offscreen.supports(bands))
        self.assertIsNone(offscreen.world_layer(GameRenderer(), bands))
        self.assertTrue(offscreen.supports(SimpleNamespace(map_definition=None)))


class CompositeTest(unittest.TestCase):
    def setUp(self):
        if offscreen.shared() is None:
            self.skipTest("no OpenGL context")

    def test_the_gpu_world_matches_the_software_one_under_the_same_hud(self):
        mediator = _game()
        renderer = GameRenderer()
        software, gpu = pygame.Surface(SIZE), pygame.Surface(SIZE)
        # The repo theme leaves the background to the caller, as draw_play_view
        # fills it; the GPU world clears to it itself.
        software.fill(theme_for(mediator.map_definition).background)
        renderer.draw(software, mediator)
        world = offscreen.world_layer(renderer, mediator)
        self.assertIsNotNone(world)
        renderer.draw(gpu, mediator, world=world)
        probes = [
            (int(s.position.left), int(s.position.top)) for s in mediator.stations
        ]
        probes += [(20, 20), (SIZE[0] // 2, SIZE[1] - 40)]  # background, toolbar row
        for probe in probes:
            with self.subTest(probe=probe):
                self.assertTrue(
                    _close(gpu.get_at(probe), software.get_at(probe)),
                    f"{probe}: GPU {tuple(gpu.get_at(probe))} vs software "
                    f"{tuple(software.get_at(probe))}",
                )

    def test_the_gpu_world_follows_the_software_camera_at_any_frame_size(self):
        # The software world projects through the camera as (world - (left, top)) *
        # scale at every frame size; the GPU world used to fit a 1920 x 1080 frame
        # into the surface instead, so off that size it came out smaller and shifted.
        import numpy as np

        from env import MiniMetroEnv

        env = MiniMetroEnv(rules_preset="mini-metro-env")
        env.reset(seed=3)
        mediator = env.mediator
        path = mediator.create_path_from_station_indices([0, 1, 2], loop=False)
        mediator.assign_locomotive(path)
        for _ in range(600):
            mediator.increment_time(16)
        self.assertTrue(offscreen.supports(mediator))
        for size in ((1280, 720), (1600, 900), (1920, 1080)):
            with self.subTest(size=size):
                renderer = GameRenderer()
                software, gpu = pygame.Surface(size), pygame.Surface(size)
                software.fill(theme_for(mediator.map_definition).background)
                renderer.draw(software, mediator)
                renderer.draw(
                    gpu, mediator, world=offscreen.world_layer(renderer, mediator)
                )
                a = pygame.surfarray.array3d(software).astype(int)
                b = pygame.surfarray.array3d(gpu).astype(int)
                differing = float((np.abs(a - b).max(axis=2) > 40).mean())
                self.assertLess(
                    differing,
                    0.03,
                    f"{size}: {differing:.1%} of pixels differ by more than 40 "
                    "between the GPU and software worlds",
                )

    def test_another_gl_context_coming_and_going_does_not_break_the_shared_world(
        self,
    ):
        # A second standalone context (another renderer, a test) becomes current
        # when made and leaves none current when released; the shared world must
        # still draw, not fail with "cannot create buffer".
        import moderngl

        offscreen.shared().draw(pygame.Surface((64, 64)), _game())
        moderngl.create_standalone_context().release()
        mediator = _game()
        mediator.create_path_from_station_indices([1, 2], loop=False)
        renderer = GameRenderer()
        canvas = pygame.Surface(SIZE)
        renderer.draw(canvas, mediator, world=offscreen.world_layer(renderer, mediator))

    def test_each_open_line_end_has_its_handle(self):
        mediator = _game()
        path = mediator.paths[0]
        layout = build_visual_path(path, 0.0, NetworkStyle().lane_spacing)
        canvas = pygame.Surface(SIZE)
        renderer = GameRenderer()
        renderer.draw(canvas, mediator, world=offscreen.world_layer(renderer, mediator))
        colour = display_color(path.color)
        handles = terminal_handles(layout, NetworkStyle())
        self.assertEqual(len(handles), 2)
        for _end, _tip, bar_a, bar_b in handles:
            middle = (
                round((bar_a[0] + bar_b[0]) / 2),
                round((bar_a[1] + bar_b[1]) / 2),
            )
            with self.subTest(bar=middle):
                self.assertTrue(
                    _close(canvas.get_at(middle), colour),
                    f"the handle bar at {middle} is {tuple(canvas.get_at(middle))}, "
                    f"not the line's {colour}",
                )


if __name__ == "__main__":
    unittest.main()
