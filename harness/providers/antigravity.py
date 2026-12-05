"""Antigravity CLI (``agy -p``) with the game server attached via a workspace plugin and
non-game actions denied by session permissions. Bills through the CLI's own login.
https://antigravity.google/docs/cli/reference"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from harness.providers.base import Launch, Server, Variant

# Deny shell, file edits, and web/browser tools so the agent plays only through the game's MCP
# tools (read_file stays allowed because agy stores lazy MCP schemas and instructions on disk).
_DENIED_PERMISSIONS = (
    "command(*)",
    "write_file(*)",
    "read_url(*)",
    "execute_url(*)",
)


def _run_folder(server: Server, cwd: Path) -> Path:
    """The run folder play_game passes to the game server as ``--run-dir``."""
    args = list(server.args)
    return Path(args[args.index("--run-dir") + 1]) if "--run-dir" in args else cwd


def _plugin_name(server: Server) -> str:
    """A per-seed plugin name so parallel runs never collide on agy's MCP schema directory."""
    args = list(server.args)
    if "--seed" in args:
        idx = args.index("--seed") + 1
        if idx < len(args):
            seed = "".join(ch for ch in args[idx] if ch.isalnum() or ch == "_")
            if seed:
                return f"mini_metro_s{seed}"
    return "mini_metro"


def _last_conversation_id(agent_log: Path) -> str | None:
    """Most recent conversation_id recorded in ``agent.jsonl``, for ``--conversation`` resume."""
    if not agent_log.exists():
        return None
    conversation_id = None
    with agent_log.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            cid = event.get("conversation_id")
            if isinstance(cid, str) and cid:
                conversation_id = cid
            elif isinstance(event.get("result"), dict):
                cid = event["result"].get("conversation_id")
                if isinstance(cid, str) and cid:
                    conversation_id = cid
    return conversation_id


class Antigravity:
    name = "antigravity"
    MODELS = {
        "neon": "gemini-4-neon",
        "carbon": "gemini-4-carbon",
        "argon": "gemini-4-argon",
        "hydrogen": "gemini-4-hydrogen",
    }
    DEFAULT_MODEL = "neon"
    DEFAULT_EFFORT = "high"
    EFFORTS = ("low", "medium", "high", "xhigh")
    # agy keeps conversations by ID, so a game cut off by a usage limit can be resumed with
    # --conversation while the game server replays record.json.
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
        agy = shutil.which("agy")
        if agy is None:
            raise FileNotFoundError(
                "agy is not on PATH; install the Antigravity CLI and authenticate before running"
            )
        plugin_name = _plugin_name(server)
        plugin_dir = cwd / ".agents" / "plugins" / plugin_name
        plugin_dir.mkdir(parents=True, exist_ok=True)
        (plugin_dir / "plugin.json").write_text(
            json.dumps({"name": plugin_name}, indent=2) + "\n", encoding="utf-8"
        )
        (plugin_dir / "mcp_config.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "mini_metro": {
                            "command": server.command,
                            "args": list(server.args),
                            "env": {},
                        }
                    }
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        settings = {"permissions": {"deny": list(_DENIED_PERMISSIONS)}}
        model_id = f"{self.MODELS[model]}-{effort}"
        argv = [
            agy,
            "--model",
            model_id,
            "--effort",
            effort,
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--settings",
            json.dumps(settings),
        ]
        if "--resume" in server.args:
            run = _run_folder(server, cwd)
            cid = _last_conversation_id(run / "agent.jsonl")
            if cid:
                argv += ["--conversation", cid]
        argv += ["-p", prompt]
        return Launch(argv)

    def read_events(self, path: Path) -> dict:
        """Token usage and the latest attempt's error (``provider_error``) from agy's stream-json."""

        stats: dict = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
        if not path.exists():
            return stats

        result_usage_by_cid: dict[str, dict] = {}
        step_usage_by_key: dict[tuple[str, int], dict] = {}
        latest_error: str | None = None
        fallback_cid_counter = 0

        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("event")
                if kind == "init":
                    # A new attempt (e.g. after a usage-limit resume) supersedes earlier errors.
                    latest_error = None
                elif kind == "step_update":
                    su = event.get("step_update")
                    if not isinstance(su, dict):
                        continue
                    usage = su.get("usage")
                    cid = su.get("conversation_id") or ""
                    step_idx = su.get("step_index")
                    if isinstance(usage, dict) and isinstance(step_idx, int):
                        step_usage_by_key[(cid, step_idx)] = usage
                elif kind == "result":
                    res = event.get("result")
                    if not isinstance(res, dict):
                        continue
                    cid = res.get("conversation_id") or f"__anon_{fallback_cid_counter}"
                    fallback_cid_counter += 1
                    usage = res.get("usage")
                    if isinstance(usage, dict) and any(
                        int(usage.get(k) or 0) > 0
                        for k in ("input_tokens", "output_tokens", "total_tokens")
                    ):
                        # result.usage is cumulative per conversation_id across resumes.
                        result_usage_by_cid[cid] = usage
                    status = res.get("status")
                    err = res.get("error")
                    if status != "SUCCESS" or err:
                        latest_error = str(err or status or "unknown error")[:1500]
                elif kind == "error":
                    latest_error = str(
                        event.get("error") or event.get("message") or event
                    )[:1500]

        reasoning = 0
        if result_usage_by_cid:
            usages = list(result_usage_by_cid.values())
        else:
            usages = list(step_usage_by_key.values())
        for usage in usages:
            stats["input_tokens"] += int(usage.get("input_tokens") or 0)
            stats["output_tokens"] += int(usage.get("output_tokens") or 0)
            stats["cached_input_tokens"] += int(usage.get("cache_read_tokens") or 0)
            reasoning += int(usage.get("thinking_tokens") or 0)
        if reasoning:
            stats["reasoning_output_tokens"] = reasoning
        if latest_error:
            stats["provider_error"] = latest_error
        return stats
