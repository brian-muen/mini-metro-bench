"""Claude Code (``claude -p``) with the game server as its only MCP server and the game tools as
its only tools. Bills through the CLI's own login. https://code.claude.com/docs/en/mcp"""

from __future__ import annotations

import json
from pathlib import Path

from harness.providers.base import GAME_TOOLS, Launch, Server, Variant
from harness.providers.events import read_stream_json


class ClaudeCode:
    name = "claude-code"
    MODELS = {
        "haiku": "claude-haiku-5-5",
        "sonnet": "claude-sonnet-5-5",
        "opus": "claude-opus-5-5",
    }
    DEFAULT_MODEL = "sonnet"
    DEFAULT_EFFORT = "medium"
    EFFORTS = ("low", "medium", "high")
    RESUMES = False  # no saved session to reopen, so a cut-off game is replayed from the start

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
        config = cwd / "mcp.json"
        entry = {
            "command": server.command,
            "args": list(server.args),
            "cwd": server.cwd,
        }
        config.write_text(json.dumps({"mcpServers": {"mini_metro": entry}}))
        argv = [
            "claude",
            "-p",
            "--model",
            self.MODELS[model],
            "--effort",
            effort,
            "--output-format",
            "stream-json",
            "--verbose",
            "--tools",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            str(config),
            "--allowedTools",
            *[f"mcp__mini_metro__{tool}" for tool in GAME_TOOLS],
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--system-prompt",
            prompt,
            "Play the game now.",
        ]
        # An inherited effort setting would override --effort.
        return Launch(argv, unset_env=("CLAUDE_EFFORT", "CLAUDE_CODE_EFFORT_LEVEL"))

    def read_events(self, path: Path) -> dict:
        return read_stream_json(path)
