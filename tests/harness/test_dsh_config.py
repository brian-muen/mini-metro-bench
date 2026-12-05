"""DSH uses explicit user configuration, isolated from personal harness state."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.providers.base import Server, Variant
from harness.providers.dsh import DISABLED_TOOLS, Dsh
from harness.run import play_game


class DshConfigTest(unittest.TestCase):
    @unittest.skipIf(shutil.which("zstd") is None, "zstd is not installed")
    def test_run_metadata_matches_the_launched_overlay(self):
        env = {
            "DSH_MODEL": "vendor/custom",
            "DSH_BASE_URL": "https://models.example/v1",
            "OPENAI_API_KEY": "test-only",
            "PATH": os.environ.get("PATH", ""),
        }
        popen = subprocess.Popen
        overlays = []

        def local_cli(argv, **kwargs):
            overlays.append(Path(argv[argv.index("--patch") + 1]).read_text())
            return popen([sys.executable, "-c", "pass"], **kwargs)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, env, clear=True),
            patch("harness.run.get_provider", return_value=Dsh()),
            patch("harness.run.subprocess.Popen", side_effect=local_cli),
        ):
            run = Path(d) / "run"
            result = play_game(run, provider="dsh")
            settings = json.loads((run / "run.json").read_text())
        self.assertEqual(settings["model"], "vendor/custom")
        self.assertEqual(result["model"], settings["model"])
        self.assertIn(f"    model: {json.dumps(settings['model'])}", overlays[0])
        self.assertNotIn("cost_usd", result)

    def launch(self, provider, cwd, model=None):
        return provider.launch(
            model=model or provider.DEFAULT_MODEL,
            effort="high",
            prompt="play",
            server=Server(
                "python", ("serve.py", "--run-dir", str(cwd / "run")), str(cwd)
            ),
            variant=Variant(),
            cwd=cwd,
        )

    def test_missing_configuration_fails_before_writing_overlay(self):
        cases = [
            ({}, "DSH_MODEL"),
            ({"DSH_MODEL": "custom"}, "DSH_BASE_URL.*OPENAI_BASE_URL"),
            ({"DSH_MODEL": "custom", "DSH_BASE_URL": "  "}, "DSH_BASE_URL"),
            (
                {"DSH_MODEL": "custom", "OPENAI_BASE_URL": "https://example/v1"},
                "OPENAI_API_KEY",
            ),
        ]
        for env, message in cases:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with tempfile.TemporaryDirectory() as d:
                    with self.assertRaisesRegex(ValueError, message):
                        self.launch(Dsh(), Path(d))
                    self.assertFalse((Path(d) / "dsh-overlay.yml").exists())

    def test_dsh_overrides_openai_endpoint_and_selects_key_variable(self):
        env = {
            "DSH_MODEL": "my-model",
            "DSH_BASE_URL": "https://custom.example/v1",
            "OPENAI_BASE_URL": "https://ignored.example/v1",
            "DSH_API_KEY_ENV": "CUSTOM_KEY",
            "CUSTOM_KEY": "test-only",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            tempfile.TemporaryDirectory() as d,
        ):
            self.launch(Dsh(), Path(d))
            overlay = (Path(d) / "dsh-overlay.yml").read_text()
        self.assertIn('apiKeyEnv: "CUSTOM_KEY"', overlay)
        self.assertIn("https://custom.example/v1", overlay)
        self.assertNotIn("ignored.example", overlay)

    def test_launch_rejects_unknown_alias_even_after_metadata_resolution(self):
        with patch.dict(os.environ, {"DSH_MODEL": "custom"}, clear=True):
            provider = Dsh()
            self.assertEqual(provider.MODELS[provider.DEFAULT_MODEL], "custom")
            with tempfile.TemporaryDirectory() as d, self.assertRaises(KeyError):
                self.launch(provider, Path(d), model="not-configured")

    def test_generic_endpoint_model_and_key_reach_the_overlay(self):
        env = {
            "OPENAI_BASE_URL": "https://models.example/v1",
            "DSH_MODEL": "vendor/custom-model",
            "OPENAI_API_KEY": "test-only-key",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            tempfile.TemporaryDirectory() as d,
        ):
            cwd = Path(d)
            provider = Dsh()
            model_id = provider.MODELS[provider.DEFAULT_MODEL]
            launch = provider.launch(
                model=provider.DEFAULT_MODEL,
                effort="high",
                prompt="play",
                server=Server("python", ("serve.py", "--run-dir", str(cwd / "run")), d),
                variant=Variant(),
                cwd=cwd,
            )
            overlay = (cwd / "dsh-overlay.yml").read_text()
        self.assertEqual(model_id, "vendor/custom-model")
        self.assertIn(json.dumps(model_id), overlay)
        self.assertIn("https://models.example/v1", overlay)
        self.assertIn('apiKeyEnv: "OPENAI_API_KEY"', overlay)
        self.assertIn("provider: configured", overlay)
        self.assertNotIn("sail", overlay.lower())
        self.assertNotIn("test-only-key", overlay)
        for tool in DISABLED_TOOLS:
            self.assertIn(f"- id: {tool}\n  disabled: true", overlay)
        self.assertIn("mcp-mini-metro", overlay)
        self.assertEqual(launch.env["DSH_HOME"], str(cwd / "run" / "dsh-home"))


if __name__ == "__main__":
    unittest.main()
