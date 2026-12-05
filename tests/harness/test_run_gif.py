"""A run folder's saved frames become a looping GIF that holds its last frame."""

import tempfile
import unittest
from pathlib import Path

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None
else:
    from harness.gif import build_gif


@unittest.skipIf(Image is None, "optional GIF export requires Pillow")
class RunGifTest(unittest.TestCase):
    def test_frames_become_a_gif_in_turn_order_holding_the_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20261026-000000-model-seed0"
            (run / "frames").mkdir(parents=True)
            for turn, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
                Image.new("RGB", (320, 180), color).save(
                    run / "frames" / f"turn{turn:04d}.png"
                )
            out = build_gif(run, width=160, frame_ms=100, hold_ms=900)
            self.assertEqual(out, run / f"{run.name}.gif")
            with Image.open(out) as gif:
                self.assertEqual((gif.n_frames, gif.size), (3, (160, 90)))
                self.assertEqual(gif.info["loop"], 0)
                durations, firsts = [], []
                for index in range(gif.n_frames):
                    gif.seek(index)
                    durations.append(gif.info["duration"])
                    firsts.append(gif.convert("RGB").getpixel((80, 45)))
            self.assertEqual(durations, [100, 100, 900])
            self.assertEqual(
                [max(range(3), key=c.__getitem__) for c in firsts], [0, 1, 2]
            )

    def test_a_run_without_frames_says_how_to_record_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                FileNotFoundError, r"play_agent\.py .*--no-save-frames"
            ):
                build_gif(Path(tmp))


if __name__ == "__main__":
    unittest.main()
