"""Every provider plays the same game server with only the game tools; the runner is shared."""

import json
import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from harness.providers import PROVIDERS, get_provider
from harness.providers.base import GAME_TOOLS, Launch, Server, Variant
from harness.providers.events import read_stream_json
from harness.run import SERVER, play_game


def _server(directory: str) -> Server:
    return Server("/python path", ("server.py", "--seed", "4"), directory)


class TestLaunch(unittest.TestCase):
    def launch(self, name, directory, **kwargs):
        provider = get_provider(name)
        return provider.launch(
            model=provider.DEFAULT_MODEL,
            effort=provider.DEFAULT_EFFORT,
            prompt="play",
            server=_server(directory),
            variant=kwargs.get("variant", Variant()),
            cwd=Path(directory),
        )

    def test_codex_enables_only_the_game_tools_in_one_saved_session(self):
        with tempfile.TemporaryDirectory() as directory:
            launch = self.launch("codex", directory)
            argv = launch.argv
            overrides = [argv[i + 1] for i, v in enumerate(argv) if v == "-c"]
            mcp = tomllib.loads("\n".join(overrides))["mcp_servers"]["mini_metro"]
            self.assertEqual(mcp["command"], "/python path")
            self.assertEqual(mcp["args"], ["server.py", "--seed", "4"])
            self.assertEqual(mcp["enabled_tools"], list(GAME_TOOLS))
            self.assertNotIn("--ephemeral", argv)  # the session is kept for a resume
            self.assertEqual(argv[:3], ["codex", "exec", "--ignore-user-config"])
            for feature in ("shell_tool", "apps", "multi_agent", "hooks"):
                self.assertEqual(argv[argv.index(feature) - 1], "--disable")
            self.assertEqual((argv[-1], launch.stdin), ("-", "play"))

    def test_claude_code_has_no_builtin_tools_and_allows_only_the_game_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            launch = self.launch("claude-code", directory)
            config = json.loads((Path(directory) / "mcp.json").read_text())
            self.assertEqual(config["mcpServers"]["mini_metro"]["cwd"], directory)
            argv = launch.argv
            self.assertEqual(argv[argv.index("--tools") + 1], "")
            self.assertIn("--strict-mcp-config", argv)
            for tool in GAME_TOOLS:
                self.assertIn(f"mcp__mini_metro__{tool}", argv)
            self.assertIn("CLAUDE_EFFORT", launch.unset_env)

    def test_pi_loads_a_variants_extensions_and_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            extension = Path(directory) / "autopilot.ts"
            extension.write_text("")
            variant = Variant("v", "p", (extension,), ("step",), Path(directory))
            with patch("shutil.which", return_value="/bin/pi"):
                launch = self.launch("pi", directory, variant=variant)
            argv = launch.argv
            self.assertIn(str(extension.resolve()), argv)
            self.assertEqual(
                argv[argv.index("--tools") + 1], ",".join((*GAME_TOOLS, "step"))
            )
            self.assertEqual(
                json.loads(launch.env["METRO_SERVER_ARGS"])[0], "server.py"
            )
            self.assertEqual(
                launch.env["METRO_HARNESS_DIR"], str(Path(directory).resolve())
            )

    def test_pi_keeps_its_session_in_the_run_folder_so_a_resume_can_reopen_it(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed7"
            server = Server(
                "/python",
                ("server.py", "--run-dir", str(run), "--seed", "7"),
                directory,
            )
            provider = get_provider("pi")
            launches = []
            with patch("shutil.which", return_value="/bin/pi"):
                for _ in range(2):  # a first run, then a resume of the same game
                    launches.append(
                        provider.launch(
                            model=provider.DEFAULT_MODEL,
                            effort=provider.DEFAULT_EFFORT,
                            prompt="play",
                            server=server,
                            variant=Variant(),
                            cwd=Path(directory),
                        ).argv
                    )
        for argv in launches:
            self.assertNotIn("--no-session", argv)
            self.assertEqual(
                argv[argv.index("--session-dir") + 1], str(run / "pi-session")
            )
        first, again = (argv[argv.index("--session-id") + 1] for argv in launches)
        self.assertEqual(first, again)
        self.assertTrue(provider.RESUMES)

    def test_codex_resumes_the_thread_its_log_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            run.mkdir()
            (run / "agent.jsonl").write_text(
                json.dumps({"type": "thread.started", "thread_id": "thread-1"}) + "\n"
            )
            provider = get_provider("codex")

            def argv(*extra):
                server = Server(
                    "/python", ("server.py", "--run-dir", str(run), *extra), directory
                )
                return provider.launch(
                    model="astra",
                    effort="high",
                    prompt="resume",
                    server=server,
                    variant=Variant(),
                    cwd=Path(directory),
                ).argv

            fresh, resumed = argv(), argv("--resume")
            self.assertTrue(provider.RESUMES)
            self.assertNotIn("resume", fresh[:3])
            self.assertEqual(resumed[:3], ["codex", "exec", "resume"])
            self.assertEqual(resumed[-2:], ["thread-1", "-"])

            # The same settings and tools; only the server args gain --resume.
            def settings(args):
                return [
                    a for a in args if not a.startswith("mcp_servers.mini_metro.args")
                ]

            self.assertEqual(settings(resumed[3:-2]), settings(fresh[2:-1]))

            # A cut-off attempt that never started a thread leaves nothing to reopen.
            (run / "agent.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "no thread"):
                argv("--resume")

    def test_antigravity_attaches_game_plugin_and_resumes_conversation(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "seed10"
            run.mkdir()
            server = Server(
                "/python",
                ("server.py", "--run-dir", str(run), "--seed", "10"),
                directory,
            )
            provider = get_provider("antigravity")
            with patch("shutil.which", return_value="/bin/agy"):
                launch = provider.launch(
                    model="neon",
                    effort="high",
                    prompt="play",
                    server=server,
                    variant=Variant(),
                    cwd=Path(directory),
                )
            plugin_dir = Path(directory) / ".agents" / "plugins" / "mini_metro_s10"
            mcp = json.loads((plugin_dir / "mcp_config.json").read_text())
            self.assertEqual(mcp["mcpServers"]["mini_metro"]["command"], "/python")
            self.assertEqual(
                mcp["mcpServers"]["mini_metro"]["args"],
                ["server.py", "--run-dir", str(run), "--seed", "10"],
            )
            argv = launch.argv
            self.assertEqual(argv[argv.index("--model") + 1], "gemini-4-neon-high")
            self.assertEqual(argv[argv.index("--effort") + 1], "high")
            self.assertIn("--dangerously-skip-permissions", argv)
            self.assertEqual(argv[-2:], ["-p", "play"])
            settings = json.loads(argv[argv.index("--settings") + 1])
            self.assertIn("command(*)", settings["permissions"]["deny"])
            self.assertNotIn("--conversation", argv)

            # A resumed run passes --conversation with the last recorded conversation_id.
            (run / "agent.jsonl").write_text(
                json.dumps({"event": "init", "conversation_id": "conv-123"}) + "\n"
            )
            resume_server = Server(
                "/python",
                ("server.py", "--run-dir", str(run), "--seed", "10", "--resume"),
                directory,
            )
            with patch("shutil.which", return_value="/bin/agy"):
                resumed = provider.launch(
                    model="neon",
                    effort="high",
                    prompt="resume",
                    server=resume_server,
                    variant=Variant(),
                    cwd=Path(directory),
                )
            self.assertEqual(
                resumed.argv[resumed.argv.index("--conversation") + 1], "conv-123"
            )

    def test_every_provider_pins_its_default_model_and_effort(self):
        with (
            patch.dict(os.environ, {"DSH_MODEL": "test-model"}),
            patch("harness.providers.zcode._selected_model", return_value="test-model"),
        ):
            for name, provider in PROVIDERS.items():
                provider = type(provider)()
                self.assertIn(provider.DEFAULT_MODEL, provider.MODELS, name)
                self.assertTrue(provider.MODELS[provider.DEFAULT_MODEL], name)
                self.assertIn(provider.DEFAULT_EFFORT, provider.EFFORTS, name)

    def test_an_unknown_provider_names_the_known_ones(self):
        with self.assertRaisesRegex(ValueError, "choose one of.*claude-code"):
            get_provider("nope")


class TestEvents(unittest.TestCase):
    def test_provider_error_usage_and_cost_survive_non_json_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.jsonl"
            events = [
                {"type": "result", "is_error": True, "result": "Session limit reached"},
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
                {"type": "result", "total_cost_usd": 1.25, "usage": {}},
            ]
            path.write_text("diagnostic\n" + "\n".join(map(json.dumps, events)))
            stats = read_stream_json(path)
        self.assertEqual(stats["provider_error"], "Session limit reached")
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (10, 2))
        self.assertEqual(stats["cost_usd"], 1.25)

    def test_a_network_retry_codex_recovers_from_is_not_a_provider_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.jsonl"
            events = [
                {"type": "error", "message": "Reconnecting... waiting for network"},
                {
                    "type": "error",
                    "message": "Reconnecting... 2/5 (stream disconnected)",
                },
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 4,
                        "reasoning_output_tokens": 3,
                    },
                },
            ]
            path.write_text("\n".join(map(json.dumps, events)))
            stats = read_stream_json(path)
        self.assertNotIn("provider_error", stats)
        self.assertEqual(stats["reasoning_output_tokens"], 3)

    def test_a_codex_error_that_is_not_a_retry_is_still_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.jsonl"
            path.write_text(json.dumps({"type": "error", "message": "usage limit"}))
            stats = read_stream_json(path)
        self.assertEqual(stats["provider_error"], "usage limit")

    def test_antigravity_events_deduplicate_resumed_usage_and_clear_old_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.jsonl"
            events = [
                {"event": "init", "conversation_id": "c1"},
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "c1",
                        "status": "ERROR",
                        "error": "429 quota exceeded",
                        "usage": {
                            "input_tokens": 1000,
                            "output_tokens": 50,
                            "thinking_tokens": 30,
                            "cache_read_tokens": 200,
                        },
                    },
                },
                {"event": "init", "conversation_id": "c1"},
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "c1",
                        "status": "SUCCESS",
                        "usage": {
                            "input_tokens": 2500,
                            "output_tokens": 120,
                            "thinking_tokens": 80,
                            "cache_read_tokens": 900,
                        },
                    },
                },
            ]
            path.write_text("\n".join(map(json.dumps, events)))
            stats = get_provider("antigravity").read_events(path)
        self.assertNotIn("provider_error", stats)
        self.assertEqual(stats["input_tokens"], 2500)
        self.assertEqual(stats["output_tokens"], 120)
        self.assertEqual(stats["cached_input_tokens"], 900)
        self.assertEqual(stats["reasoning_output_tokens"], 80)


class TestPlayGame(unittest.TestCase):
    def fake(self, code):
        """A stand-in CLI: ``code`` runs with the server argv in ``ARGS``."""

        def launch(**kwargs):
            args = [sys.executable, *kwargs["server"].args]
            return Launch([sys.executable, "-c", f"ARGS={args!r}\n{code}"])

        return patch.object(get_provider("codex"), "launch", side_effect=launch)

    def fake_pi(self, advances: int, error: str | None = None):
        """A stand-in pi that makes ``advances`` game calls, then optionally prints a model
        error the way pi's JSON events do."""

        code = (
            "import subprocess,json\n"
            "p=subprocess.Popen(ARGS,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)\n"
            f"for i in range({advances}):\n"
            "    p.stdin.write(json.dumps({'jsonrpc':'2.0','id':i+1,'method':'tools/call',"
            "'params':{'name':'advance','arguments':{'seconds':1}}})+'\\n')\n"
            "    p.stdin.flush(); p.stdout.readline()\n"
            "p.stdin.close(); p.wait()\n"
        )
        if error:
            event = {"type": "message_end", "message": {"errorMessage": error}}
            code += f"print({json.dumps(event)!r})\n"

        def launch(**kwargs):
            args = [sys.executable, *kwargs["server"].args]
            return Launch([sys.executable, "-c", f"ARGS={args!r}\n{code}"])

        return patch.object(get_provider("pi"), "launch", side_effect=launch)

    def test_a_resumed_game_that_ends_is_a_result_despite_an_earlier_limit(self):
        # Seed 201 (2026-11-29): a resume played to game over, but the usage-limit error
        # from an earlier attempt, still in the appended agent log, marked it aborted.
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            with self.fake_pi(1, error="usage limit reached; try again later"):
                cut = play_game(run, provider="pi", seed=2, max_calls=3)
            with self.fake_pi(2):
                resumed = play_game(
                    run, provider="pi", seed=2, max_calls=3, resume=True
                )
        self.assertIn("usage limit", cut["aborted"])
        self.assertEqual(resumed["termination"], "tool_budget")
        self.assertEqual(resumed["tool_calls"], 3)
        self.assertIsNone(resumed["aborted"])

    def test_a_game_that_ended_on_its_own_is_never_an_aborted_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            with self.fake_pi(3, error="usage limit reached after the game ended"):
                result = play_game(run, provider="pi", seed=2, max_calls=3)
        self.assertEqual(result["termination"], "tool_budget")
        self.assertIsNone(result["aborted"])

    def test_a_timeout_keeps_a_replayable_partial_game(self):
        client = (
            "import subprocess,json,time\n"
            "p=subprocess.Popen(ARGS,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)\n"
            "p.stdin.write(json.dumps({'jsonrpc':'2.0','id':1,'method':'tools/call',"
            "'params':{'name':'advance','arguments':{'seconds':1}}})+'\\n')\n"
            "p.stdin.flush(); p.stdout.readline(); time.sleep(60)"
        )
        with tempfile.TemporaryDirectory() as directory, self.fake(client):
            result = play_game(Path(directory) / "run", provider="codex", timeout_s=3)
            from harness.records.record import load_record
            from harness.records.replay import verify_record

            record = load_record(Path(directory) / "run" / "record.json")
            self.assertTrue(verify_record(record).ok)
        self.assertIn("wall-clock budget", result["aborted"])
        self.assertEqual(result["sim_time_ms"], 1000)
        self.assertFalse(result["game_over"])

    def test_a_cli_that_never_plays_is_reported_not_scored(self):
        with tempfile.TemporaryDirectory() as directory, self.fake("pass"):
            result = play_game(Path(directory) / "run", provider="codex", seed=2)
            run = json.loads((Path(directory) / "run" / "run.json").read_text())
        self.assertIn("exited before the game server saved", result["aborted"])
        self.assertEqual(
            (run["provider"], run["variant"], run["seed"]), ("codex", "base", 2)
        )

    def test_bad_inputs_never_create_or_overwrite_a_run(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "game"
            with self.assertRaisesRegex(ValueError, "call budget"):
                play_game(target, provider="codex", max_calls=0)
            with self.assertRaisesRegex(ValueError, "not pinned for codex"):
                play_game(target, provider="codex", model="nope")
            with self.assertRaisesRegex(ValueError, "only pi loads"):
                variant = Variant("v", extensions=(Path("a.ts"),))
                play_game(target, provider="claude-code", variant=variant)
            self.assertFalse(target.exists())
            target.mkdir()
            (target / "record.json").write_text("keep")
            with self.assertRaises(FileExistsError):
                play_game(target, provider="codex")
            self.assertEqual((target / "record.json").read_text(), "keep")

    def test_the_server_script_exists(self):
        self.assertTrue(SERVER.exists())


if __name__ == "__main__":
    unittest.main()
