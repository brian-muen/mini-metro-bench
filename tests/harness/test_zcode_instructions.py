"""ZCode's CLI does not pass an MCP server's instructions to the model, so the rules briefing has to
reach GLM through the prompt. The text it gets must be exactly what the server's handshake sends."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import harness  # noqa: F401  (puts src/ on sys.path for the game modules)
from harness.mcp_server import serve, server_instructions
from harness.providers import get_provider
from harness.providers.base import Server, Variant
from harness.tools import GameTools

PRESET = "mini-metro-env"


def _handshake_instructions(directory: Path, seed: int) -> str:
    game = GameTools(directory, seed=seed, rules_preset=PRESET)
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    sink = io.StringIO()
    serve(game, io.StringIO(json.dumps(request) + "\n"), sink)
    return json.loads(sink.getvalue().splitlines()[0])["result"]["instructions"]


class TestServerInstructions(unittest.TestCase):
    def test_matches_what_the_server_sends_at_initialize(self):
        with tempfile.TemporaryDirectory() as directory:
            sent = _handshake_instructions(Path(directory) / "run", seed=10)
        self.assertEqual(server_instructions(PRESET, None, seed=10), sent)
        self.assertIn("Loops are the strongest line shape", sent)


class TestZCodePrompt(unittest.TestCase):
    def test_the_briefing_reaches_glm_ahead_of_the_task_prompt(self):
        provider = get_provider("zcode")
        args = (
            "harness/serve.py",
            "--run-dir",
            "x",
            "--seed",
            "10",
            "--rules-preset",
            PRESET,
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("harness.providers.zcode.shutil.which", return_value="/usr/bin/node"),
            patch("harness.providers.zcode.APP_CLI", Path(__file__)),
            patch(
                "harness.providers.zcode._selected_model",
                return_value="vendor/test-model",
            ),
            patch("harness.providers.zcode._write_game_server"),
        ):
            launch = provider.launch(
                model=provider.DEFAULT_MODEL,
                effort=provider.DEFAULT_EFFORT,
                prompt="TASK: play the game",
                server=Server("/python", args, directory),
                variant=Variant(),
                cwd=Path(directory),
            )
        prompt = launch.argv[launch.argv.index("--prompt") + 1]
        expected = server_instructions(PRESET, None, seed=10)
        self.assertTrue(prompt.startswith(expected))
        self.assertTrue(prompt.endswith("TASK: play the game"))


if __name__ == "__main__":
    unittest.main()
