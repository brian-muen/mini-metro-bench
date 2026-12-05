"""A recorded game becomes evenly spaced, interpolated video frames, and an MP4 when ffmpeg is present."""

import hashlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pygame

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from harness.frame import render_frame, render_play_frame
from harness.records.record import load_record
from harness.records.replay import build_replay_env
from harness.tools import GameTools
from maps import resolve_map
from scripts.record_video import main, render_video_frames

SIZE = (64, 36)


class TestRecordVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = Path(cls.tmp.name) / "run"
        # mini-metro-env gives the new line a train, so something moves on screen.
        game = GameTools(
            cls.run_dir, seed=0, max_calls=20, rules_preset="mini-metro-env"
        )
        game.call("act", {"actions": [{"type": "create_path", "stations": [0, 1]}]})
        game.call("advance", {"seconds": 2})
        game.close()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def frames(self, **kwargs):
        out = []
        info = render_video_frames(
            self.run_dir / "record.json", out.append, size=SIZE, hold_s=0, **kwargs
        )
        return out, info

    def test_one_frame_per_speed_over_fps_of_game_time(self):
        frames, info = self.frames(speed=1, fps=60)
        self.assertEqual(info["game_time_s"], 2.0)
        self.assertEqual(len(frames), 121)  # 0 s to 2 s inclusive at 60 per second
        self.assertTrue(all(len(f) == SIZE[0] * SIZE[1] * 3 for f in frames))
        fast, _ = self.frames(speed=4, fps=60)
        self.assertEqual(len(fast), 31)

    def test_frames_between_ticks_are_drawn_not_repeated(self):
        # Four frames per 16 ms tick at full size: without interpolation at most one
        # frame per tick (about 31 here) could differ from the one before it.
        digests = []
        render_video_frames(
            self.run_dir / "record.json",
            lambda frame: digests.append(hashlib.md5(frame).digest()),
            speed=0.25,
            fps=60,
            start_s=1.0,
            end_s=1.5,
            hold_s=0,
        )
        self.assertEqual(len(digests), 121)
        moving = sum(a != b for a, b in zip(digests, digests[1:]))
        self.assertGreater(moving, 90)

    def test_frames_use_the_play_window_look(self):
        frames, _ = self.frames(speed=1, fps=1, end_s=1)
        record = load_record(self.run_dir / "record.json")
        env = build_replay_env(record)
        env.reset(
            seed=record.seed,
            map_definition=resolve_map(record.map_id, record.map_definition_version),
        )

        def pixels(png):
            return pygame.image.tobytes(pygame.image.load(io.BytesIO(png)), "RGB")

        start = env.mediator
        self.assertEqual(frames[0], pixels(render_play_frame(start, size=SIZE)))
        self.assertNotEqual(
            frames[0], pixels(render_frame(start, size=SIZE, labels=False))
        )

    def test_window_and_hold(self):
        frames, _ = self.frames(speed=1, fps=10, start_s=0.5, end_s=1.0)
        self.assertEqual(len(frames), 6)
        held = []
        render_video_frames(
            self.run_dir / "record.json", held.append, size=SIZE, fps=10, hold_s=1
        )
        self.assertEqual(held[-10:], [held[-1]] * 10)

    def test_bad_settings_name_the_fix(self):
        with self.assertRaisesRegex(ValueError, "both must be positive"):
            self.frames(speed=0)
        with self.assertRaisesRegex(ValueError, "omit --end"):
            self.frames(start_s=2, end_s=1)
        with self.assertRaisesRegex(ValueError, "choose a window inside it"):
            self.frames(start_s=50, end_s=60)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_writes_an_mp4(self):
        out = Path(self.tmp.name) / "game.mp4"
        main(
            [
                str(self.run_dir),
                "--format",
                "mp4",
                "--size",
                "64x36",
                "--fps",
                "30",
                "--out",
                str(out),
            ]
        )
        self.assertGreater(out.stat().st_size, 1000)
        self.assertEqual(out.read_bytes()[4:8], b"ftyp")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_writes_a_looping_gif_by_default(self):
        out = Path(self.tmp.name) / "game.gif"
        main([str(self.run_dir), "--size", "64x36", "--out", str(out)])
        data = out.read_bytes()
        self.assertEqual(data[:6], b"GIF89a")
        self.assertIn(b"NETSCAPE2.0", data)  # loops
        with self.assertRaises(SystemExit):
            main([str(self.run_dir), "--fps", "60", "--out", str(out)])
        for setting in (["--speed", "0"], ["--fps", "0"]):
            with self.assertRaises(SystemExit):
                main([str(self.run_dir), *setting, "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
