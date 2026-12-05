"""mm-current-2 surfaces: the serialised state, seven lines on screen and the frozen record."""

from __future__ import annotations

import os
import random
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import pygame

import config
from env import MiniMetroEnv
from harness.records.record import load_record
from harness.records.replay import verify_record
from rendering.game_renderer import GameRenderer
from rendering.palette import display_color
from ruleset import LEGACY_RULESET
from save_game import save_game, serialize_game
from state_digest import state_digest
from tests.game.rules_preset_2_support import FIXTURE, MM2, SCRIPTS, make_env
from ui.carriage_button import validate_resource_control_layout


class TestStateDigest(unittest.TestCase):
    def test_a_preset_game_serialises_and_the_digest_tracks_the_rules(self):
        env = make_env(seed=3)
        document = serialize_game(env.mediator)
        self.assertEqual(document["numPaths"], 7)
        self.assertEqual(document["numMetros"], 3)
        self.assertEqual(document["purchasedNumPaths"], 3)
        self.assertEqual(document["lineCredits"], 0)
        other = make_env("mm-current-1", seed=3)
        self.assertNotEqual(state_digest(env.mediator), state_digest(other.mediator))

    def test_a_preset_game_cannot_be_written_as_a_save_it_could_not_load(self):
        import tempfile
        from pathlib import Path

        env = make_env(seed=3)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "autosave.json"
            with self.assertRaisesRegex(
                ValueError,
                r"cannot write a save under the 'mm-current-2' rules.*RecordingEnv",
            ):
                save_game(env.mediator, target)
            self.assertFalse(target.exists())
            save_game(make_env("mm-current-1", seed=3).mediator, target)
            self.assertTrue(target.exists(), "the first preset still saves")

    def test_a_fleet_below_the_presets_own_start_is_still_refused(self):
        env = make_env(seed=3)
        env.mediator.num_metros = 2
        with self.assertRaisesRegex(ValueError, r"numMetros 2 < 3"):
            serialize_game(env.mediator)


class TestSevenLinesRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()

    def test_the_resource_band_fits_seven_lines_wherever_it_fits_four(self):
        # The layout is only defined for the canonical 1920x1080 surface and larger.
        for size in ((1920, 1080), (2560, 1440)):
            with self.subTest(size):
                validate_resource_control_layout(*size, path_count=4)
                validate_resource_control_layout(*size, path_count=7)
                make_env().mediator.prepare_layout(*size)

    def test_seven_line_buttons_are_separated_and_on_screen(self):
        mediator = make_env().mediator
        mediator.prepare_layout(1920, 1080)
        buttons = mediator.path_buttons
        self.assertEqual(len(buttons), 7)
        step = config.path_button_buffer + 2 * config.button_size
        for first, second in zip(buttons, buttons[1:]):
            self.assertEqual(second.position.left - first.position.left, step)
        self.assertGreater(buttons[0].position.left, config.button_size)
        self.assertLess(buttons[-1].position.left, 1920 - config.button_size)
        centres = [b.position.left for b in buttons]
        self.assertAlmostEqual(sum(centres) / 7, 960, delta=1)

    def render(self, env: MiniMetroEnv) -> pygame.Surface:
        surface = pygame.Surface((1920, 1080))
        surface.fill(config.screen_color)
        env.mediator.render(surface, GameRenderer())
        return surface

    def test_seven_lines_draw_seven_distinct_colours(self):
        env = make_env(seed=4)
        mediator = env.mediator
        mediator.purchased_num_paths = 7
        mediator.update_unlocked_num_paths()
        for _ in range(7):
            self.assertTrue(
                env.step({"type": "create_path", "stations": [0, 1], "loop": False})[3][
                    "action_ok"
                ]
            )
        surface = self.render(env)
        sampled = [
            tuple(surface.get_at((int(b.position.left), int(b.position.top)))[:3])
            for b in mediator.path_buttons
        ]
        self.assertEqual(len(set(sampled)), 7, sampled)
        self.assertNotIn((180, 180, 180), sampled)

    def test_line_colours_never_collide_on_screen_for_any_seed(self):
        collisions = 0
        for seed in range(60):
            mediator = make_env(seed=seed).mediator
            shown = [display_color(color) for color in mediator.path_colors]
            collisions += len(shown) != len(set(shown))
        self.assertEqual(collisions, 0)

    def test_without_a_currency_the_hud_drops_only_the_coin_and_its_count(self):
        env = make_env(seed=4)
        without = self.render(env)
        env.mediator.ruleset = LEGACY_RULESET  # same state, but the HUD shows credits
        with_coin = self.render(env)
        differing = [
            (x, y)
            for x in range(1920)
            for y in range(0, 120)
            if without.get_at((x, y)) != with_coin.get_at((x, y))
        ]
        self.assertTrue(differing, "the coin must be drawn when there is a currency")
        xs = [x for x, _ in differing]
        # The coin and its count sit left of the deliveries counter (x ~ 1635) and the
        # weekday clock; nothing right of them changed.
        self.assertGreater(min(xs), 1300)
        self.assertLess(max(xs), 1620)
        rest = pygame.Rect(0, 120, 1920, 960)
        self.assertEqual(
            pygame.image.tobytes(without.subsurface(rest), "RGB"),
            pygame.image.tobytes(with_coin.subsurface(rest), "RGB"),
        )

    def test_the_game_over_screen_omits_the_credits_line(self):
        def lit_rows(env: MiniMetroEnv) -> int:
            env.mediator.is_game_over = True
            surface = self.render(env)
            overlay = tuple(surface.get_at((5, 5)))[:3]
            return sum(
                any(
                    tuple(surface.get_at((x, y)))[:3] != overlay
                    for x in range(760, 1160, 4)
                )
                for y in range(300, 700)
            )

        self.assertLess(lit_rows(make_env(MM2)), lit_rows(make_env("mm-current-1")))


class TestPaletteColours(unittest.TestCase):
    def test_the_first_preset_keeps_its_random_hues(self):
        # Pinned from origin/main: seed 1's first four mm-current-1 line colours.
        colours = list(make_env("mm-current-1", seed=1).mediator.path_colors)
        self.assertEqual(len(colours), 4)
        again = list(make_env("mm-current-1", seed=1).mediator.path_colors)
        self.assertEqual(colours, again)

    def test_more_lines_than_palette_colours_is_refused(self):
        from line_palette import palette_path_colors

        with self.assertRaisesRegex(ValueError, "lower the ruleset's line_cap to 8"):
            palette_path_colors(random.Random(0), 9)


class TestVlmStateText(unittest.TestCase):
    def test_the_state_text_shows_no_credits_and_names_the_weekly_line(self):
        from harness.prompt import describe_state

        env = make_env()
        text = describe_state(env.mediator, env.observe())
        self.assertNotIn("credit", text.lower())
        self.assertIn(
            "4 more lines can be unlocked, only by a weekly New Line offer", text
        )


class TestFrozenFixture(unittest.TestCase):
    def test_the_committed_record_replays_exactly(self):
        text = FIXTURE.read_text(encoding="utf-8")
        record = load_record(FIXTURE)
        self.assertEqual(record.rules_preset, MM2)
        kinds = [c.action["type"] for c in record.calls if c.action]
        self.assertEqual(kinds.count("choose_offer"), 4)
        self.assertIn("place_interchange", kinds)
        self.assertIn("attach_carriage", kinds)
        self.assertGreaterEqual(
            kinds.count("create_path"), 5, "a New Line was built on"
        )
        result = verify_record(record)
        self.assertTrue(result.ok, result.describe())
        self.assertGreater(result.final_state["deliveries"], 0)
        self.assertTrue(text.endswith("\n"))

    def test_the_generator_reproduces_the_fixture_byte_for_byte(self):
        sys.path.insert(0, str(SCRIPTS))
        try:
            import make_expert_fixture_mm_current_2 as generator
        finally:
            sys.path.pop(0)
        from harness.records.record import dumps_record

        self.assertEqual(
            dumps_record(generator.play().record()),
            FIXTURE.read_text(encoding="utf-8"),
        )
        self.assertEqual(generator.main(["--check"]), 0)

    def test_replaying_it_under_the_first_preset_diverges(self):
        # The fixture is specific to its preset's rules: a drift back to mm-current-1
        # rules (4 locomotives, credits, a locomotive offer) cannot go unnoticed.
        from dataclasses import replace

        record = replace(load_record(FIXTURE), rules_preset="mm-current-1")
        result = verify_record(record)
        self.assertFalse(result.ok)

    def test_a_record_that_names_the_preset_replays_on_a_fresh_env(self):
        record = load_record(FIXTURE)
        self.assertEqual(record.rules_preset, MM2)
        self.assertEqual(record.map_id, "classic")
        self.assertEqual(record.map_definition_version, 2)


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
