"""Codex (``codex exec``) with the game server as a required MCP server and every other Codex tool
disabled. Bills through the CLI's ChatGPT login. https://developers.openai.com/codex/mcp

Codex saves the session, so a game cut off by a usage limit is resumed with ``codex exec resume
<thread id>`` (the id is the ``thread.started`` event in the run's ``agent.jsonl``) while the game
server replays the record."""

from __future__ import annotations

import json
from pathlib import Path

from harness.providers.base import GAME_TOOLS, Launch, Server, Variant
from harness.providers.events import read_stream_json

_DISABLED_FEATURES = (
    "shell_tool",
    "apps",
    "multi_agent",
    "memories",
    "hooks",
    "skill_search",
    "computer_use",
    "browser_use",
    "image_generation",
)


def _thread_id(agent_log: Path) -> str | None:
    """The last thread id ``codex exec --json`` recorded in ``agent_log``."""

    thread = None
    if agent_log.exists():
        for line in agent_log.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "thread.started":
                thread = event.get("thread_id") or thread
    return thread


def _run_folder(server: Server) -> Path | None:
    args = list(server.args)
    return Path(args[args.index("--run-dir") + 1]) if "--run-dir" in args else None


class Codex:
    name = "codex"
    MODELS = {
        "luna": "gpt-6-luna",
        "terra": "gpt-6.1-terra",
        "sol": "gpt-6.2-sol",
        "astra": "gpt-6.2-astra",
    }
    DEFAULT_MODEL = "luna"
    DEFAULT_EFFORT = "medium"
    EFFORTS = ("low", "medium", "high")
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
        thread = None
        if "--resume" in server.args:
            run = _run_folder(server)
            thread = _thread_id(run / "agent.jsonl") if run else None
            if not thread:
                raise ValueError(
                    f"no thread to resume: {run}/agent.jsonl has no thread.started event, so "
                    "codex never started this game's session; start the game again instead"
                )
        # `exec resume` takes the same options except --sandbox, so the sandbox is a -c override.
        argv = [
            "codex",
            "exec",
            *(["resume"] if thread else []),
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "-c",
            'sandbox_mode="read-only"',
            "--model",
            self.MODELS[model],
            "--json",
            "-c",
            'forced_login_method="chatgpt"',
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            f"model_reasoning_effort={json.dumps(effort)}",
            "--enable",
            "skip_host_skill_discovery",
        ]
        for feature in _DISABLED_FEATURES:
            argv += ["--disable", feature]
        for key, value in (
            ("command", server.command),
            ("args", list(server.args)),
            ("cwd", server.cwd),
        ):
            argv += ["-c", f"mcp_servers.mini_metro.{key}={json.dumps(value)}"]
        argv += [
            "-c",
            "mcp_servers.mini_metro.required=true",
            "-c",
            'mcp_servers.mini_metro.default_tools_approval_mode="approve"',
            "-c",
            f"mcp_servers.mini_metro.enabled_tools={json.dumps(GAME_TOOLS)}",
        ]
        argv += [thread] if thread else []
        argv += ["-"]  # the prompt arrives on stdin
        return Launch(argv, stdin=prompt)

    def read_events(self, path: Path) -> dict:
        return read_stream_json(path)
