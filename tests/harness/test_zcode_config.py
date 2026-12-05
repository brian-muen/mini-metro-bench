"""ZCode follows the user's selected model without assuming a model vendor."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.providers.base import Server, Variant
from harness.providers.zcode import ZCode
from harness.run import play_game


class ZCodeConfigTest(unittest.TestCase):
    def test_run_metadata_matches_the_users_cli_selection(self):
        popen = subprocess.Popen
        selected_at_launch = []
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            personal = directory / "provider.json"
            personal.write_text(
                json.dumps({"config": {"defaultModelSelection": {"modelId": "custom"}}})
            )

            def local_cli(argv, **kwargs):
                self.assertEqual(argv[0], "/bin/zcode")
                selected_at_launch.append(
                    json.loads(personal.read_text())["config"]["defaultModelSelection"][
                        "modelId"
                    ]
                )
                return popen([sys.executable, "-c", "pass"], **kwargs)

            with (
                patch.dict(
                    os.environ,
                    {"ZCODE_PERSONAL_PROVIDER_CONFIG_FILE": str(personal)},
                    clear=True,
                ),
                patch("harness.providers.zcode.CLI_CONFIG", directory / "cli.json"),
                patch(
                    "harness.providers.zcode.shutil.which", return_value="/bin/zcode"
                ),
                patch("harness.run.get_provider", return_value=ZCode()),
                patch("harness.run.subprocess.Popen", side_effect=local_cli),
            ):
                result = play_game(directory / "run", provider="zcode")
                settings = json.loads((directory / "run" / "run.json").read_text())
        self.assertEqual(settings["model"], "custom")
        self.assertEqual(result["model"], selected_at_launch[0])

    def test_text_only_is_explicitly_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            config = directory / "cli.json"
            with (
                patch.dict(os.environ, {"ZCODE_NO_IMAGES": "1"}, clear=True),
                patch("harness.providers.zcode._selected_model", return_value="custom"),
                patch("harness.providers.zcode.CLI_CONFIG", config),
                patch(
                    "harness.providers.zcode.shutil.which", return_value="/bin/zcode"
                ),
            ):
                self.launch(ZCode(), directory)
            args = json.loads(config.read_text())["mcp"]["servers"]["mini_metro"][
                "args"
            ]
        self.assertEqual(args, ["serve.py", "--seed", "4", "--no-images"])

    def test_missing_or_invalid_selection_never_becomes_metadata(self):
        documents = [
            None,
            "not json",
            "null",
            "[]",
            "{}",
            '{"config": []}',
            '{"config": {"defaultModelSelection": {"modelId": " "}}}',
            '{"config": {"defaultModelSelection": {"modelId": 42}}}',
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "personal.json"
            with patch.dict(
                os.environ,
                {"ZCODE_PERSONAL_PROVIDER_CONFIG_FILE": str(path)},
                clear=True,
            ):
                for document in documents:
                    with self.subTest(document=document):
                        if document is not None:
                            path.write_text(document)
                        with self.assertRaisesRegex(
                            ValueError, "defaultModelSelection.modelId"
                        ):
                            _ = ZCode().MODELS

    def test_a_changed_selection_is_rejected_before_writing_cli_config(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "harness.providers.zcode._selected_model",
                side_effect=["original", "changed"],
            ),
            patch("harness.providers.zcode._write_game_server") as write,
        ):
            provider = ZCode()
            self.assertEqual(provider.MODELS[provider.DEFAULT_MODEL], "original")
            with self.assertRaisesRegex(ValueError, "changed.*original"):
                self.launch(provider, Path(d))
        write.assert_not_called()

    def test_explicit_flash_alias_checks_actual_selection(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("harness.providers.zcode._selected_model", return_value="custom"),
            patch("harness.providers.zcode._write_game_server") as write,
        ):
            with self.assertRaisesRegex(ValueError, "custom.*GLM-5.3-Flash"):
                self.launch(ZCode(), Path(d), model="flash")
        write.assert_not_called()

    def test_app_fallback_uses_node_and_matching_legacy_alias(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "harness.providers.zcode._selected_model",
                return_value="zai-org/GLM-5.3-Flash",
            ),
            patch("harness.providers.zcode._write_game_server"),
            patch("harness.providers.zcode.APP_CLI", Path(__file__)),
            patch(
                "harness.providers.zcode.shutil.which",
                side_effect=lambda name: "/bin/node" if name == "node" else None,
            ),
        ):
            provider = ZCode()
            self.assertEqual(provider.MODELS["flash"], "zai-org/GLM-5.3-Flash")
            launch = self.launch(provider, Path(d), model="flash")
        self.assertEqual(launch.argv[:2], ["/bin/node", str(Path(__file__))])

    def launch(self, provider, directory, model=None):
        return provider.launch(
            model=model or provider.DEFAULT_MODEL,
            effort="high",
            prompt="play",
            server=Server("python", ("serve.py", "--seed", "4"), str(directory)),
            variant=Variant(),
            cwd=directory,
        )

    def test_selected_custom_model_is_metadata_and_path_cli_is_preferred(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            personal = directory / "provider.json"
            personal.write_text(
                json.dumps(
                    {
                        "config": {
                            "defaultModelSelection": {"modelId": "vendor/my-model"}
                        }
                    }
                )
            )
            config = directory / "cli.json"
            config.write_text(
                json.dumps({"other": True, "mcp": {"servers": {"existing": {}}}})
            )
            env = {"ZCODE_PERSONAL_PROVIDER_CONFIG_FILE": str(personal)}
            with (
                patch.dict(os.environ, env, clear=True),
                patch("harness.providers.zcode.CLI_CONFIG", config),
                patch(
                    "harness.providers.zcode.shutil.which",
                    side_effect=lambda name: "/bin/zcode" if name == "zcode" else None,
                ),
            ):
                provider = ZCode()
                self.assertEqual(
                    provider.MODELS[provider.DEFAULT_MODEL], "vendor/my-model"
                )
                launch = self.launch(provider, directory)
            saved = json.loads(config.read_text())
        self.assertEqual(launch.argv[0], "/bin/zcode")
        self.assertEqual(
            saved["mcp"]["servers"]["mini_metro"]["args"], ["serve.py", "--seed", "4"]
        )
        self.assertIn("existing", saved["mcp"]["servers"])
        self.assertTrue(saved["other"])


if __name__ == "__main__":
    unittest.main()
