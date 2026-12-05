"""Experience contracts for the versioned waterless London task."""

import os
import sys
import unittest
from collections import Counter
from copy import deepcopy

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from env import MiniMetroEnv
from geometry.type import ShapeType
from state_digest import state_digest


class TestLondonSpawning(unittest.TestCase):
    def make_env(self, seed=11):
        env = MiniMetroEnv(rules_preset="mm-current-6", dt_ms=16)
        env.reset(seed=seed)
        return env

    def test_new_task_has_no_water_and_no_immediate_legacy_arrivals(self):
        env = self.make_env()
        self.assertEqual(env.mediator.map_definition.map_id, "london-waterless")
        self.assertEqual(env.mediator.map_definition.rivers, ())
        self.assertEqual(
            {s.shape.type for s in env.mediator.stations},
            {
                ShapeType.CIRCLE,
                ShapeType.TRIANGLE,
                ShapeType.RECT,
            },
        )
        env.step()
        self.assertEqual(len(env.mediator.passengers), 0)
        self.assertIsNone(env.mediator.num_tunnels)

    def test_old_preset_still_attempts_immediate_passengers(self):
        env = MiniMetroEnv(rules_preset="mm-current-5", dt_ms=16)
        env.reset(seed=11)
        env.step()
        self.assertEqual(len(env.mediator.passengers), 3)

    def test_weekday_circle_schedule_uses_specific_destinations(self):
        import random

        from london_demand import daily_events

        events = daily_events(ShapeType.CIRCLE, day=0, scale=1.0, rng=random.Random(1))
        common = [
            (hour, shape)
            for hour, shape in events
            if shape in (ShapeType.RECT, ShapeType.TRIANGLE)
        ]
        self.assertEqual(common, [(7, ShapeType.RECT), (16, ShapeType.TRIANGLE)])
        self.assertEqual(
            daily_events(ShapeType.RECT, day=5, scale=1.0, rng=random.Random(1)), []
        )

    def test_fractional_rounding_matches_expected_counts_over_seeds(self):
        import random

        from london_demand import daily_events

        count = sum(
            sum(
                shape == ShapeType.TRIANGLE
                for _, shape in daily_events(
                    ShapeType.RECT, day=0, scale=1.0, rng=random.Random(seed)
                )
            )
            for seed in range(2000)
        )
        self.assertTrue(900 < count < 1100, count)

    def test_demand_scales_with_weeks_and_uses_two_hour_spillover(self):
        import random

        from london_demand import daily_events, tension

        self.assertAlmostEqual(tension(7), 1.016)
        self.assertAlmostEqual(tension(7 * 30), tension(7 * 24))
        events = daily_events(
            ShapeType.TRIANGLE, day=7, scale=5.0, rng=random.Random(1)
        )
        circles = [hour for hour, shape in events if shape == ShapeType.CIRCLE]
        self.assertEqual(circles[:5], [18, 20, 22, 24, 26])

    def test_first_phase_uses_half_slots_in_world_time(self):
        host = self.make_env().mediator
        self.assertEqual(
            host.station_unlock_steps[:5], tuple(h * 50 for h in (16, 49, 82, 115, 148))
        )
        self.assertEqual(
            Counter(s.shape.type for s in host.all_stations[3:8]),
            {ShapeType.CIRCLE: 3, ShapeType.TRIANGLE: 2},
        )
        self.assertIn(ShapeType.WEDGE, {s.shape.type for s in host.all_stations})

    def test_later_stations_expand_world_without_moving_earlier_stations(self):
        host = self.make_env().mediator
        opening = [s.position.to_tuple() for s in host.stations]
        xs = [s.position.left for s in host.all_stations]
        ys = [s.position.top for s in host.all_stations]
        self.assertGreater(max(xs) - min(xs), 1920)
        self.assertGreater(max(ys) - min(ys), 1080)
        host.steps = host.station_unlock_steps[-1]
        from station_schedule import advance

        advance(host)
        self.assertEqual([s.position.to_tuple() for s in host.stations[:3]], opening)
        observation = self.make_env().observe()["structured"]
        self.assertEqual(observation["world"]["coordinate_system"], "world")

    def test_pause_does_not_consume_demand_rng_or_pending_events(self):
        env = self.make_env()
        env.step({"type": "pause"})
        before = state_digest(env.mediator)
        for _ in range(10):
            env.step()
        self.assertEqual(state_digest(env.mediator), before)

    def test_headless_render_is_pure_and_labels_share_camera(self):
        from harness.frame import render_frame

        env = self.make_env()
        before = state_digest(env.mediator)
        from unittest.mock import patch

        with (
            patch("harness.frame._renderer", None),
            patch("harness.frame._font", None),
        ):
            first = render_frame(env.mediator)
            self.assertEqual(first, render_frame(env.mediator))
        self.assertEqual(state_digest(env.mediator), before)

    def test_a_later_same_day_tick_keeps_future_events_in_order(self):
        env = self.make_env()
        host = env.mediator
        destination = next(
            station.shape.type
            for station in host.stations
            if station.shape.type != host.stations[0].shape.type
        )
        host.london_demand.pending[:] = [
            (host.time_ms + 50_000, 1, destination),
            (host.time_ms + 10_000, 0, destination),
            (0, 0, destination),
        ]
        before = len(host.passengers)
        host.spawn_passengers()
        self.assertEqual(
            [event[0] for event in host.london_demand.pending],
            [host.time_ms + 10_000, host.time_ms + 50_000],
        )
        self.assertGreater(len(host.passengers), before)
        pending = list(host.london_demand.pending)
        reads = []

        class Counting(dict):
            def get(self, key, default=None):
                reads.append(key)
                return dict.get(self, key, default)

        demand = host.london_demand
        demand.generated_days = Counting(demand.generated_days)
        host.spawn_passengers()
        self.assertEqual(host.london_demand.pending, pending)
        self.assertEqual(reads, [])

    def test_large_first_step_keeps_opening_day_demand(self):
        fine, coarse = self.make_env(), self.make_env()
        for _ in range(625):
            fine.step(dt_ms=16)
        coarse.step(dt_ms=10000)
        self.assertEqual(
            [len(s.passengers) for s in fine.mediator.stations],
            [len(s.passengers) for s in coarse.mediator.stations],
        )
        self.assertGreater(len(coarse.mediator.passengers), 0)

    def test_station_opening_uses_elapsed_time_not_number_of_api_calls(self):
        env = self.make_env()
        env.step(dt_ms=14000)
        self.assertEqual(len(env.mediator.stations), 4)
        self.assertEqual(env.mediator.steps, 840)

    def test_arrival_guard_is_independent_of_doom_clock_and_transfer_capacity(self):
        from entity.passenger import Passenger
        from utils import get_shape_from_type

        for count in (6, 12, 17, 18):
            for doom in (0, 44000):
                host = self.make_env().mediator
                station = host.stations[0]
                destination = next(
                    s.shape.type
                    for s in host.stations
                    if s.shape.type != station.shape.type
                )

                def passenger():
                    return Passenger(get_shape_from_type(destination, (0, 0, 0), 5))

                for _ in range(count):
                    rider = passenger()
                    station.add_passenger(rider)
                    host.passengers.append(rider)
                station.overcrowding_ms = doom
                host.london_demand.pending[:] = [(0, 0, destination)]
                host.spawn_passengers()
                self.assertEqual(len(station.passengers), min(count + 1, 18))
                self.assertEqual(station.overcrowding_ms, doom)
                self.assertTrue(station.has_room())
                self.assertIsNone(
                    self.make_env().observe()["structured"]["stations"][0]["capacity"]
                )

    def test_zoom_changes_view_without_changing_world_or_train_physics(self):
        from london_world import camera, zoom

        self.assertEqual(zoom(0), 1.2)
        self.assertEqual(zoom(20000), 1.2)
        self.assertEqual(zoom(1400000), 0.5)
        env = self.make_env()
        env.step({"type": "create_path", "stations": [0, 1]}, dt_ms=0)
        self.assertTrue(
            env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)[3][
                "action_ok"
            ]
        )
        metro = env.mediator.metros[0]
        self.assertEqual(metro.max_speed, 0.13)
        original = [s.position.to_tuple() for s in env.mediator.stations]
        first = camera(env.mediator)
        env.mediator.time_ms = 1400000
        self.assertLess(camera(env.mediator)[2], first[2])
        self.assertEqual(
            original, [s.position.to_tuple() for s in env.mediator.stations]
        )
        self.assertEqual(metro.max_speed, 0.13)

    def test_london_fleet_starts_without_carriages_and_caps_each_line(self):
        env = self.make_env()
        self.assertEqual(env.mediator.num_carriages, 0)
        env.step({"type": "create_path", "stations": [0, 1]}, dt_ms=0)
        env.mediator.num_metros = 5
        for _ in range(4):
            self.assertTrue(
                env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)[3][
                    "action_ok"
                ]
            )
        result = env.step({"type": "assign_locomotive", "path_index": 0}, dt_ms=0)
        self.assertFalse(result[3]["action_ok"])
        self.assertIn("4", result[3]["rejection"])
        self.assertEqual(len(env.mediator.paths[0].metros), 4)

    def test_frozen_london_fixture_replays_and_reproduces(self):
        from pathlib import Path

        from harness.records.record import load_record
        from harness.records.replay import verify_record

        scripts = Path(__file__).resolve().parents[2] / "scripts"
        sys.path.insert(0, str(scripts))
        import make_expert_fixture_mm_current_6 as generator

        try:
            record = load_record(generator.FIXTURE)
            self.assertGreaterEqual(record.final_state["time_ms"], 140000)
            self.assertTrue(verify_record(record).ok)
            self.assertEqual(generator.main(["--check"]), 0)
        finally:
            sys.path.pop(0)

    def test_expert_replay_includes_pending_spawn_events(self):
        from harness.records.recorder import RecordingEnv
        from harness.records.replay import verify_record

        env = RecordingEnv(self.make_env(), checkpoint_every=1)
        env.reset(seed=17)
        for _ in range(5):
            env.step(dt_ms=1000)
        record = env.record()
        self.assertTrue(verify_record(record).ok)
        before = state_digest(env.env.mediator)
        demand = env.env.mediator.london_demand
        original = deepcopy(demand.pending)
        demand.pending.append((999999, 0, ShapeType.CIRCLE))
        self.assertNotEqual(state_digest(env.env.mediator), before)
        demand.pending[:] = original


if __name__ == "__main__":
    unittest.main()
