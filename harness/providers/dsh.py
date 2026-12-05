"""DeepSeek Harness with a user-configured OpenAI-compatible Responses endpoint.

Set DSH_MODEL and DSH_BASE_URL (or OPENAI_BASE_URL). DSH_API_KEY_ENV names the
credential environment variable, defaulting to OPENAI_API_KEY. Each run has an
isolated DSH_HOME, disabled builtins, and the game MCP server.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from harness.providers.base import Launch, Server, Variant
from harness.providers.dsh_usage import read_session_usage

SERVER_NAME = "mini_metro"
# dsh's own tools the game does not use: the model plays through the game server only.
DISABLED_TOOLS = (
    "tool-bash",
    "tool-pwsh",
    "tool-jobs",
    "tool-fs",
    "tool-fs-search",
    "tool-skill",
    "tool-subagent",
    "tool-subagent-fork",
    "tool-agent-team",
    "tool-workflow",
    "tool-web",
)


def overlay(model_id: str, server: Server, *, base_url: str, api_key_env: str) -> str:
    """The dsh patch overlay (YAML) for one run."""

    return "\n".join(
        [
            "- id: llm-pi-ai",
            "  config:",
            "    providers:",
            "      configured:",
            f"        apiKeyEnv: {json.dumps(api_key_env)}",
            "        api: openai-responses",
            f"        baseURL: {json.dumps(base_url)}",
            "        models:",
            f"          - id: {json.dumps(model_id)}",
            "- id: agent-default-model",
            "  config:",
            "    provider: configured",
            f"    model: {json.dumps(model_id)}",
            "- id: llm-deepseek",
            "  disabled: true",
            "- id: tool-bash",
            "  disabled: true",
            "- id: tool-pwsh",
            "  disabled: true",
            "- id: tool-jobs",
            "  disabled: true",
            "- id: tool-fs",
            "  disabled: true",
            "- id: tool-fs-search",
            "  disabled: true",
            "- id: tool-skill",
            "  disabled: true",
            "- id: tool-subagent",
            "  disabled: true",
            "- id: tool-subagent-fork",
            "  disabled: true",
            "- id: tool-agent-team",
            "  disabled: true",
            "- id: tool-workflow",
            "  disabled: true",
            "- id: tool-web",
            "  disabled: true",
            "- insert:",
            "    - id: mcp-mini-metro",
            "      name: '@deepseek-ai/dsh-mcp-client'",
            "      config:",
            f"        serverName: {SERVER_NAME}",
            "        transport: stdio",
            f"        command: {json.dumps(server.command)}",
            f"        args: {json.dumps(list(server.args))}",
            f"        cwd: {json.dumps(server.cwd)}",
            "        startupTimeoutMs: 120000",
            "        failOnStartupError: true",
            "",
        ]
    )


def run_folder(server: Server) -> Path:
    """The run folder, which play_game passes to the game server as ``--run-dir``."""
    return Path(server.args[server.args.index("--run-dir") + 1])


class Dsh:
    name = "dsh"
    DEFAULT_MODEL = "default"
    DEFAULT_EFFORT = "high"
    EFFORTS = ("high",)
    RESUMES = False  # no saved session to reopen, so a cut-off game is replayed from the start

    @property
    def MODELS(self) -> dict[str, str]:
        self._resolved_model = os.environ.get("DSH_MODEL", "").strip()
        if not self._resolved_model:
            raise ValueError("DSH_MODEL must name the model served by your endpoint")
        return {self.DEFAULT_MODEL: self._resolved_model}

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
        if model != self.DEFAULT_MODEL:
            raise KeyError(model)
        # The runner resolves MODELS before writing run.json. Use that same id,
        # even if the environment changed in between metadata and launch.
        model_id = getattr(self, "_resolved_model", None) or self.MODELS[model]
        base_url = (
            os.environ.get("DSH_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
        ).strip()
        if not base_url:
            raise ValueError(
                "DSH_BASE_URL or OPENAI_BASE_URL must specify your endpoint"
            )
        api_key_env = os.environ.get("DSH_API_KEY_ENV", "OPENAI_API_KEY").strip()
        if not api_key_env or not os.environ.get(api_key_env, "").strip():
            raise ValueError(
                f"set {api_key_env or 'DSH_API_KEY_ENV'} to configure the DSH API key"
            )
        patch = cwd / "dsh-overlay.yml"
        patch.write_text(
            overlay(model_id, server, base_url=base_url, api_key_env=api_key_env)
        )
        del self._resolved_model
        argv = ["dsh", "--profile", "headless", "--patch", str(patch), prompt]
        # A DSH_HOME inside the run folder: no sessions, keys or plugins from other runs, and the
        # session log survives the temporary folder.
        return Launch(argv, env={"DSH_HOME": str(run_folder(server) / "dsh-home")})

    def read_events(self, path: Path) -> dict:
        """Token usage from dsh's session log; no endpoint pricing is assumed."""
        return read_session_usage(path.parent / "dsh-home")
