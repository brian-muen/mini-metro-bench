"""ZCode CLI with the game MCP server in ``yolo`` mode, using the user's default model.

The selected model comes from ``~/.zcode/v2/provider_config.json`` or the CLI's
``ZCODE_PERSONAL_PROVIDER_CONFIG_FILE`` override. Model selection is checked again
at launch so the recorded model cannot silently differ from the CLI's selection.
Set ``ZCODE_NO_IMAGES=1`` to suppress image tool responses for text-only endpoints.

The game server is written into ``~/.zcode/cli/config.json`` for each run, because the CLI reads its
MCP servers from there. https://github.com/zai-org/ZCode

The CLI does not pass the server's ``initialize`` instructions to the model, so the
rules briefing is prepended to the task prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from harness.mcp_server import server_instructions
from harness.providers.base import Launch, Server, Variant
from rules_presets import VLM_RULES_PRESET

APP_CLI = Path("/Applications/ZCode.app/Contents/Resources/glm/zcode.cjs")
HOME = Path.home()
CLI_CONFIG = HOME / ".zcode" / "cli" / "config.json"
PROVIDER_FILE = HOME / ".zcode" / "v2" / "provider_config.json"
SERVER_NAME = "mini_metro"
FLASH_MODEL = "zai-org/GLM-5.3-Flash"  # optional alias for existing configurations


def _provider_file() -> Path:
    return Path(
        os.environ.get("ZCODE_PERSONAL_PROVIDER_CONFIG_FILE") or PROVIDER_FILE
    ).expanduser()


def _selected_model() -> str | None:
    """The model id the personal provider file selects as its default, or None."""

    try:
        document = json.loads(_provider_file().read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    config = document.get("config") if isinstance(document, dict) else None
    selection = (
        config.get("defaultModelSelection") if isinstance(config, dict) else None
    )
    model = selection.get("modelId") if isinstance(selection, dict) else None
    return model if isinstance(model, str) and model.strip() else None


def _write_game_server(server: Server) -> None:
    """Point the CLI's MCP config at this run's game server, keeping any other settings."""

    try:
        config = json.loads(CLI_CONFIG.read_text(encoding="utf-8"))
    except OSError, ValueError:
        config = {}
    servers = config.setdefault("mcp", {}).setdefault("servers", {})
    servers[SERVER_NAME] = {
        "command": server.command,
        "args": list(server.args),
        "env": {},
    }
    if os.environ.get("ZCODE_NO_IMAGES", "").lower() in ("1", "true", "yes"):
        servers[SERVER_NAME]["args"].append("--no-images")
    CLI_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CLI_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _instructions_for(server: Server) -> str:
    """The instructions the game server started with ``server.args`` sends at ``initialize``."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rules-preset", default=VLM_RULES_PRESET)
    parser.add_argument("--map")
    known, _ = parser.parse_known_args(list(server.args))
    return server_instructions(known.rules_preset, known.map, seed=known.seed)


class ZCode:
    name = "zcode"
    DEFAULT_MODEL = "default"
    DEFAULT_EFFORT = "high"
    EFFORTS = ("high",)
    RESUMES = False  # no saved session to reopen, so a cut-off game is replayed from the start

    @property
    def MODELS(self) -> dict[str, str]:
        chosen = _selected_model()
        if not chosen:
            raise ValueError(
                f"{_provider_file()} must select config.defaultModelSelection.modelId"
            )
        self._resolved_model = chosen
        models = {self.DEFAULT_MODEL: chosen}
        if chosen == FLASH_MODEL:
            models["flash"] = FLASH_MODEL
        return models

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
        chosen = _selected_model()
        if model == self.DEFAULT_MODEL:
            wanted = getattr(self, "_resolved_model", None) or self.MODELS[model]
        elif model == "flash":
            wanted = FLASH_MODEL
        else:
            raise KeyError(model)
        if chosen != wanted:
            raise ValueError(
                f"{_provider_file()} selects model {chosen!r} by default, but this run needs "
                f"{wanted!r}; set config.defaultModelSelection.modelId to {wanted!r} there"
            )
        cli = shutil.which("zcode")
        if cli:
            command = [cli]
        else:
            if not APP_CLI.exists():
                raise FileNotFoundError(
                    f"zcode is not on PATH and no CLI exists at {APP_CLI}; install ZCode"
                )
            node = shutil.which("node")
            if node is None:
                raise FileNotFoundError(
                    "node is not on PATH; ZCode's bundled CLI requires Node"
                )
            command = [node, str(APP_CLI)]
        _write_game_server(server)
        self.__dict__.pop("_resolved_model", None)
        argv = [
            *command,
            "--prompt",
            _instructions_for(server) + "\n\n" + prompt,
            "--mode",
            "yolo",
            "--output-format",
            "stream-json",
            "--cwd",
            str(cwd),
        ]
        return Launch(argv)

    def read_events(self, path: Path) -> dict:
        """Token use from the final ``result`` line, and the first failed turn as ``provider_error``."""

        stats: dict = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
        if not path.exists():
            return stats
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "result":
                    usage = event.get("usage") or {}
                    stats["input_tokens"] += int(usage.get("inputTokens") or 0)
                    stats["output_tokens"] += int(usage.get("outputTokens") or 0)
                    stats["cached_input_tokens"] += int(
                        usage.get("cacheReadTokens") or 0
                    )
                    stats["reasoning_output_tokens"] = stats.get(
                        "reasoning_output_tokens", 0
                    ) + int(usage.get("reasoningTokens") or 0)
                if kind == "turn.failed" and "provider_error" not in stats:
                    stats["provider_error"] = json.dumps(event.get("payload", event))[
                        :1500
                    ]
        return stats
