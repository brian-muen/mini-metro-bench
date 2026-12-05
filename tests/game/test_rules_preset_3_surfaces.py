"""mm-current-3 surfaces: the frozen record, saves, and the map human play uses."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import maps
from env import MiniMetroEnv
from harness.records.record import load_record
from harness.records.replay import verify_record
from save_game import save_game, serialize_game
from save_load import deserialize_game
from save_schema import validate_save

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FIXTURE = SCRIPTS / "fixtures" / "expert-record-v9-mm-current-3.json"
MM3 = "mm-current-3"


class TestFrozenFixture(unittest.TestCase):
    def test_the_committed_record_replays_exactly(self):
        record = load_record(FIXTURE)
        self.assertEqual(record.rules_preset, MM3)
        self.assertEqual((record.map_id, record.map_definition_version), ("classic", 3))
        kinds = [c.action["type"] for c in record.calls if c.action]
        self.assertEqual(kinds.count("choose_offer"), 3)
        self.assertIn("place_interchange", kinds)
        self.assertIn("replace_path", kinds)
        result = verify_record(record)
        self.assertTrue(result.ok, result.describe())
        self.assertGreater(result.final_state["deliveries"], 0)
        self.assertTrue(FIXTURE.read_text(encoding="utf-8").endswith("\n"))

    def test_the_generator_reproduces_the_fixture_byte_for_byte(self):
        sys.path.insert(0, str(SCRIPTS))
        try:
            import make_expert_fixture_mm_current_3 as generator
        finally:
            sys.path.pop(0)
        from harness.records.record import dumps_record

        self.assertEqual(
            dumps_record(generator.play().record()),
            FIXTURE.read_text(encoding="utf-8"),
        )
        self.assertEqual(generator.main(["--check"]), 0)

    def test_replaying_it_under_the_previous_preset_diverges(self):
        record = replace(
            load_record(FIXTURE), rules_preset="mm-current-2", map_definition_version=2
        )
        self.assertFalse(verify_record(record).ok)


class TestSavesAndHumanPlay(unittest.TestCase):
    def test_human_play_keeps_the_saveable_classic_map(self):
        self.assertEqual(maps.map_by_id("classic").map_definition_version, 2)
        self.assertIsNone(maps.map_by_id("classic").station_schedule)

    def test_a_scheduled_map_cannot_be_written_or_loaded_as_a_save(self):
        env = MiniMetroEnv(map_definition=maps.resolve_map("classic", 3))
        env.reset(seed=1)
        document = serialize_game(env.mediator)
        validate_save(document)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                ValueError, r"classic'@3: its stations open on a timed schedule"
            ):
                save_game(env.mediator, Path(directory) / "slot.json")
            self.assertEqual(list(Path(directory).iterdir()), [])
        with self.assertRaisesRegex(ValueError, "replay its expert record instead"):
            deserialize_game(document)

    def test_the_state_digest_checks_only_the_open_station_range(self):
        env = MiniMetroEnv(rules_preset=MM3)
        env.reset(seed=1)
        document = serialize_game(env.mediator)
        document["unlockedNumStations"] = 99
        with self.assertRaisesRegex(ValueError, "unlockedNumStations.*99.*3..20"):
            validate_save(document)


if __name__ == "__main__":
    unittest.main()
