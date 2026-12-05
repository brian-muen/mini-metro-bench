"""pi (``pi -p``), the one provider that loads harness-variant extensions.

pi has no MCP client, so ``pi_extension.ts`` starts the game server and registers its tools; a
variant's own ``*.ts`` extensions add tools on top of those. pi routes to several model vendors,
so each model key pins a ``vendor/model`` pair.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from harness.providers.base import GAME_TOOLS, Launch, Server, Variant

EXTENSION = Path(__file__).with_name("pi_extension.ts")


def _run_folder(server: Server, cwd: Path) -> Path:
    """The run folder play_game passes to the game server as ``--run-dir``."""
    args = list(server.args)
    return Path(args[args.index("--run-dir") + 1]) if "--run-dir" in args else cwd


class Pi:
    name = "pi"
    MODELS = {
        "haiku": "anthropic/claude-haiku-5-5",
        "sonnet": "anthropic/claude-sonnet-5-5",
        "opus": "anthropic/claude-opus-5-5",
        "luna": "openai/gpt-5.6-luna",
        "sol": "openai/gpt-6.1-sol",
        # pi 1.4.0 does not list gpt-6.2-sol yet but serves it as a custom model id through the
        # ChatGPT login (checked 2026-11-29); "sol" stays 6.1 so earlier run folders keep their meaning.
        "sol62": "openai/gpt-6.2-sol",
    }
    DEFAULT_MODEL = "luna"
    # The meta-harness search scored its variants at low thinking.
    DEFAULT_EFFORT = "low"
    EFFORTS = ("low", "medium", "high")
    # pi keeps its conversation in the run folder, so a game cut off by a usage limit can be
    # resumed: the game server replays the record and pi reopens the same session.
    RESUMES = True

    def launch(
        self,
        *,
        model: str,
        effort: str,
        prompt: str,
        server: Server,
        variant: Variant,
        cwd: Path,
    ) -> Launch:
        pi = shutil.which("pi")
        if pi is None:
            raise FileNotFoundError(
                "pi is not on PATH; install it with `npm i -g @earendil-works/pi-coding-agent` "
                "and log in with /login"
            )
        vendor, model_id = self.MODELS[model].split("/", 1)
        extensions = [str(path.resolve()) for path in variant.extensions]
        run = _run_folder(server, cwd)
        # One session per game, named from the run folder: a resume of the same game reopens it.
        session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(run)))
        argv = [
            pi,
            "--mode",
            "json",
            "-p",
            "--session-dir",
            str(run / "pi-session"),
            "--session-id",
            session_id,
            "--no-context-files",
            "--no-skills",
            "--no-prompt-templates",
            "-e",
            str(EXTENSION),
            *[arg for path in extensions for arg in ("-e", path)],
            "--provider",
            vendor,
            "--model",
            model_id,
            "--thinking",
            effort,
            "--tools",
            ",".join((*GAME_TOOLS, *variant.extra_tools)),
            # Some pi vendors ignore the system prompt, so the task prompt is the first message.
            prompt,
        ]
        env = {
            "METRO_PYTHON": server.command,
            "METRO_SERVER_ARGS": json.dumps(list(server.args)),
        }
        if variant.extensions and variant.folder:
            env["METRO_HARNESS_DIR"] = str(variant.folder.resolve())
        return Launch(argv, env=env)

    def read_events(self, path: Path) -> dict:
        """pi's JSON events carry no usage totals; only the first model error is read."""

        stats: dict = {}
        if not path.exists():
            return stats
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if '"errorMessage"' not in line:
                    continue
                try:
                    message = json.loads(line).get("message")
                except ValueError, AttributeError:
                    continue
                if isinstance(message, dict) and message.get("errorMessage"):
                    stats["provider_error"] = str(message["errorMessage"])[:300]
                    break
        return stats
