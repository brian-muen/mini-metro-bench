"""London water geometry and tunnel contracts (mm-current-7)."""

import math
import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from shapely.geometry import LineString, Polygon
from shapely.geometry import Point as ShapelyPoint
from shapely.ops import linemerge

import london_world
from cities import load_city
from crossings import path_crossings
from env import MiniMetroEnv
from geometry.point import Point
from rules_presets import CURRENT_RULES_PRESET

SQUARE = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
# A U opening upwards: a horizontal chord through its arms enters water twice.
U_SHAPE = (
    (0.0, 0.0),
    (30.0, 0.0),
    (30.0, 30.0),
    (20.0, 30.0),
    (20.0, 10.0),
    (10.0, 10.0),
    (10.0, 30.0),
    (0.0, 30.0),
)


def crossings(points, water, loop=False):
    return path_crossings([Point(x, y) for x, y in points], loop, (water,))


class CityDataTest(unittest.TestCase):
    def test_london_areas_match_the_waterless_task_weights(self):
        city = load_city("london")
        self.assertEqual(len(city.areas), 8)
        for area, (_, odds) in zip(city.areas, london_world.AREAS):
            self.assertEqual(area.odds, tuple(float(v) for v in odds))
        self.assertEqual(
            tuple(a.special_maximum for a in city.areas), london_world.SPECIAL_MAXIMA
        )

    def test_game_y_points_up_so_the_thames_lies_south_of_centre(self):
        city = load_city("london")
        self.assertEqual(len(city.water), 1)
        ys = [y for _, y in city.water[0]]
        # Map y -598..-28 (y up) becomes screen y below the centre.
        self.assertEqual((min(ys), max(ys)), (1200 + 28, 1200 + 598))
        self.assertEqual(city.tunnel_budget, 3)

    def test_every_grid_point_is_on_land(self):
        city = load_city("london")
        water = Polygon(city.water[0])
        for area in city.areas:
            self.assertTrue(area.grid)
            for x, y in area.grid:
                self.assertFalse(water.contains(ShapelyPoint(x, y)), (x, y))


class PolygonCrossingTest(unittest.TestCase):
    def test_a_chord_through_water_is_one_crossing_at_its_entry(self):
        self.assertEqual(crossings([(-5, 5), (15, 5)], SQUARE), (Point(0, 5),))

    def test_dry_and_edge_running_chords_are_free(self):
        self.assertEqual(crossings([(-5, 20), (15, 20)], SQUARE), ())
        self.assertEqual(crossings([(-5, 0), (15, 0)], SQUARE), ())
        self.assertEqual(crossings([(-5, -5), (0, 0)], SQUARE), ())

    def test_each_separate_traverse_of_a_concave_river_counts(self):
        self.assertEqual(len(crossings([(-5, 20), (35, 20)], U_SHAPE)), 2)
        self.assertEqual(len(crossings([(-5, 5), (35, 5)], U_SHAPE)), 1)

    def test_a_loop_closure_is_charged_like_any_hop(self):
        triangle = [(-5, 5), (-5, -5), (15, 5)]
        self.assertEqual(len(crossings(triangle, SQUARE, loop=True)), 2)


class LondonWaterTaskTest(unittest.TestCase):
    def make_env(self, seed=0):
        env = MiniMetroEnv(rules_preset="mm-current-7", dt_ms=16)
        env.reset(seed=seed)
        return env

    def test_preset_uses_london_with_three_crossings(self):
        env = self.make_env()
        mediator = env.mediator
        self.assertEqual(
            (mediator.map_definition.map_id, mediator.map_definition.city_data),
            ("london", "london"),
        )
        self.assertEqual(mediator.num_tunnels, 3)
        self.assertEqual(mediator.available_tunnels, 3)
        world = env.observe()["structured"]["world"]
        self.assertEqual(world["map"], "london")
        self.assertEqual(len(world["water"]), 1)

    def test_stations_open_on_grid_points_on_land_and_apart(self):
        city = load_city("london")
        grid = {point for area in city.areas for point in area.grid}
        water = Polygon(city.water[0])
        for seed in range(4):
            stations = self.make_env(seed).mediator.all_stations
            positions = [(s.position.left, s.position.top) for s in stations]
            for x, y in positions:
                self.assertIn((x, y), grid)
                self.assertFalse(water.contains(ShapelyPoint(x, y)))
            for i, a in enumerate(positions):
                for b in positions[i + 1 :]:
                    self.assertGreaterEqual(math.dist(a, b), 100)

    def test_crossings_agree_with_shapely_on_every_station_pair(self):
        mediator = self.make_env().mediator
        water = Polygon(mediator.map_definition.water[0])
        stations = [s.position for s in mediator.all_stations]
        crossing_pairs = 0
        for i, a in enumerate(stations):
            for b in stations[i + 1 :]:
                wet = LineString([(a.left, a.top), (b.left, b.top)]).intersection(water)
                # A grazed vertex comes back as a point (no crossing), and one traverse
                # can come back split at a vertex, so merge touching pieces first.
                parts = [p for p in getattr(wet, "geoms", [wet]) if p.length > 0]
                merged = linemerge(parts) if parts else None
                traverses = len(getattr(merged, "geoms", [merged])) if parts else 0
                got = path_crossings([a, b], False, mediator.map_definition.water)
                self.assertEqual(len(got), traverses, (a, b))
                crossing_pairs += traverses > 0
        self.assertGreater(crossing_pairs, 0)

    def test_waterless_task_and_current_default_are_unchanged(self):
        self.assertEqual(CURRENT_RULES_PRESET, "mm-current-6")
        env = MiniMetroEnv(rules_preset="mm-current-6", dt_ms=16)
        env.reset(seed=0)
        self.assertEqual(env.mediator.map_definition.water, ())
        self.assertEqual(
            env.observe()["structured"]["world"]["map"], "london-waterless"
        )

    def test_native_c_game_requires_its_explicit_mm12_contract(self):
        from csim.csim_env import CsimEnv

        with self.assertRaisesRegex(ValueError, "plays mm-current-12"):
            CsimEnv("mm-current-7")

    def test_headless_frame_paints_the_thames(self):
        import numpy as np
        import pygame

        from rendering.game_renderer import GameRenderer
        from rendering.theme import city_theme

        surface = pygame.Surface((1920, 1080))
        GameRenderer().draw(surface, self.make_env().mediator)
        pixels = pygame.surfarray.array3d(surface).astype(int)
        # The projected world is smoothscaled, which shifts flat colours slightly.
        water = city_theme("london").water
        near = np.abs(pixels - np.array(water)).max(axis=2) <= 6
        self.assertGreater(int(near.sum()), 10000)


if __name__ == "__main__":
    unittest.main()
