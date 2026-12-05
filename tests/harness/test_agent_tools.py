"""Player experience and replay contracts shared by all native agent runtimes."""

import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pygame

import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from harness.frame import render_frame, render_play_frame
from harness.mcp_server import serve
from harness.records.record import load_record
from harness.records.replay import verify_record
from harness.tools import GameTools


class TestGameTools(unittest.TestCase):
    def test_shutdown_during_a_tool_finishes_the_recorded_call_before_close(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=0)
            # advance runs its idle ticks through step_noop.
            step = game.env.env.step_noop

            def request_stop(*args, **kwargs):
                self.assertTrue(game.busy)
                game.stop_requested = True
                return step(*args, **kwargs)

            request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "advance", "arguments": {"seconds": 1}},
            }
            sink = io.StringIO()
            with patch.object(game.env.env, "step_noop", side_effect=request_stop):
                serve(game, io.StringIO((json.dumps(request) + "\n") * 2), sink)
            self.assertEqual(len(sink.getvalue().splitlines()), 1)
            self.assertEqual(game.env.mediator.time_ms, 1000)
            self.assertTrue(
                verify_record(load_record(Path(directory) / "record.json")).ok
            )

    def test_reconnect_cannot_reset_existing_record(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            game = GameTools(target, seed=0)
            game.call("advance", {"seconds": 1})
            game.close()
            record = (target / "record.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "already exists"):
                GameTools(target, seed=1)
            self.assertEqual((target / "record.json").read_bytes(), record)

    def test_observation_is_read_only_and_actions_do_not_advance_time(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=0, max_calls=20)
            before = game.env.observe()["structured"]
            game.call("observe", {})
            game.call("observe", {"image": False})
            self.assertEqual(game.env.observe()["structured"], before)
            result = game.call(
                "act", {"actions": [{"type": "create_path", "stations": [0, 1]}]}
            )
            self.assertFalse(result.get("isError", False))
            self.assertEqual(len(game.env.mediator.paths), 1)
            self.assertEqual(game.env.mediator.time_ms, 0)
            game.close()
            self.assertTrue(
                verify_record(load_record(Path(directory) / "record.json")).ok
            )

    def test_rejections_are_returned_and_time_runs_only_on_advance(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=0, max_calls=20)
            result = game.call(
                "act", {"actions": [{"type": "assign_locomotive", "path_index": 999}]}
            )
            self.assertIn("REJECTED", result["content"][0]["text"])
            game.call("advance", {"seconds": 1})
            self.assertEqual(game.env.mediator.time_ms, 1000)
            game.close()
            self.assertTrue(
                verify_record(load_record(Path(directory) / "record.json")).ok
            )

    def test_invalid_calls_do_not_mutate_and_budget_stops_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=0, max_calls=4)
            for name, args in [
                ("advance", {"seconds": -1}),
                ("act", {"actions": [{"type": "reset"}]}),
                ("observe", {"unexpected": True}),
            ]:
                self.assertTrue(game.call(name, args)["isError"])
                self.assertEqual(game.env.mediator.time_ms, 0)
            result = game.call("advance", {"seconds": 1})
            self.assertIn("budget", json.dumps(result))
            self.assertEqual(game.env.mediator.time_ms, 1000)
            game.call("advance", {"seconds": 1})
            self.assertEqual(game.env.mediator.time_ms, 1000)
            game.close()
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary["termination"], "tool_budget")
            self.assertFalse(summary["game_over"])

    def test_separate_sessions_and_weekly_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(
                Path(directory) / "one",
                seed=2,
                max_calls=100,
                rules_preset="mm-current-2",
            )
            other = GameTools(
                Path(directory) / "two",
                seed=2,
                max_calls=100,
                rules_preset="mm-current-2",
            )
            for _ in range(5):
                game.call("advance", {"seconds": 5})
            self.assertTrue(game.env.mediator.is_week_boundary_pending)
            held = game.env.mediator.time_ms
            game.call("advance", {"seconds": 1})
            self.assertEqual(game.env.mediator.time_ms, held)
            game.call("act", {"actions": [{"type": "choose_offer", "offer_index": 0}]})
            game.call("advance", {"seconds": 1})
            self.assertGreater(game.env.mediator.time_ms, held)
            self.assertEqual(other.env.mediator.time_ms, 0)
            game.close()
            other.close()

    def test_stdio_initialization_tools_errors_and_disconnect_save(self):
        with tempfile.TemporaryDirectory() as directory:
            messages = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "advance", "arguments": {"seconds": 1}},
                },
                {"jsonrpc": "2.0", "id": 4, "method": "unknown"},
            ]
            source = io.StringIO("\n".join(map(json.dumps, messages)) + "\n")
            sink = io.StringIO()
            serve(GameTools(Path(directory), seed=0, max_calls=20), source, sink)
            replies = [json.loads(line) for line in sink.getvalue().splitlines()]
            self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4])
            self.assertEqual(len(replies[1]["result"]["tools"]), 4)
            self.assertEqual(replies[-1]["error"]["code"], -32601)
            self.assertTrue(
                verify_record(load_record(Path(directory) / "record.json")).ok
            )

    def test_saved_frames_cover_every_call_and_the_log_times_each_call(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            game = GameTools(run, seed=0, max_calls=20, save_frames=True)
            game.call("observe", {"image": False})
            game.call("act", {"actions": [{"type": "create_path", "stations": [0, 1]}]})
            game.call("advance", {"seconds": 1})
            game.close()
            frames = sorted(p.name for p in (run / "frames").glob("turn*.png"))
            self.assertEqual(frames, ["turn0001.png", "turn0002.png", "turn0003.png"])

            # Saved frames use the play window's toolbar, not the toolbar used in
            # the agent's own screenshots.
            def pixels(png):
                return pygame.image.tobytes(pygame.image.load(io.BytesIO(png)), "RGB")

            saved = pixels((run / "frames" / "turn0003.png").read_bytes())
            mediator = game.env.mediator
            self.assertEqual(saved, pixels(render_play_frame(mediator)))
            self.assertNotEqual(saved, pixels(render_frame(mediator, labels=False)))
            rows = [
                json.loads(line)
                for line in (run / "tools.jsonl").read_text().splitlines()
            ]
            self.assertIsNone(rows[0]["wait_ms"])
            for row in rows:
                self.assertIsInstance(row["duration_ms"], int)
            for row in rows[1:]:
                self.assertIsInstance(row["wait_ms"], int)
                self.assertGreaterEqual(row["wait_ms"], 0)

    def test_a_frame_that_fails_to_save_still_logs_the_call(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            game = GameTools(run, seed=0, max_calls=20, save_frames=True)

            def slow_failure(mediator):
                time.sleep(0.3)
                raise pygame.error("out of video memory")

            with patch("harness.tools.render_play_frame", slow_failure):
                game.call("advance", {"seconds": 1})
            game.close()
            row = json.loads((run / "tools.jsonl").read_text().splitlines()[0])
            self.assertIn(
                "turn0001.png not saved: out of video memory", row["frame_error"]
            )
            self.assertLess(row["duration_ms"], 250)  # the frame is not the call's time
            self.assertEqual(row["sim_time_ms"], 1000)
            self.assertTrue(verify_record(load_record(run / "record.json")).ok)

    def test_no_frames_are_written_unless_asked(self):
        with tempfile.TemporaryDirectory() as directory:
            game = GameTools(Path(directory), seed=0, max_calls=20)
            game.call("observe", {"image": True})
            game.call("advance", {"seconds": 1})
            game.close()
            self.assertFalse((Path(directory) / "frames").exists())


if __name__ == "__main__":
    unittest.main()
