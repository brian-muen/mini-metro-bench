"""A text-only game server (``serve.py --no-images``) answers ``observe(image=true)`` with the
same text state plus a note, never an image block. Used for harnesses whose model API rejects
images inside tool results (ZCode on Sail's GLM-5.3-Flash)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import harness  # noqa: E402,F401  (puts src/ on sys.path)
from harness.tools import GameTools  # noqa: E402


def _parts(result: dict) -> list[dict]:
    return result.get("content", [])


class TextOnlyObserveTest(unittest.TestCase):
    def test_an_image_request_gets_text_and_a_note_when_images_are_off(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory) / "run", seed=10, images=False)
            parts = _parts(game.call("observe", {"image": True}))
            game.close()
        self.assertTrue(parts)
        self.assertNotIn("image", [p.get("type") for p in parts])
        text = json.dumps(parts)
        self.assertIn("GAME RUNNING", text)
        self.assertIn("Screenshots are off", text)

    def test_images_stay_on_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory) / "run", seed=10)
            parts = _parts(game.call("observe", {"image": True}))
            game.close()
        self.assertIn("image", [p.get("type") for p in parts])


if __name__ == "__main__":
    unittest.main()
