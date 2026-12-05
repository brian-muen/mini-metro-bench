"""Reading the JSON-lines event streams the provider CLIs write to stdout."""

from __future__ import annotations

import json
from pathlib import Path

RETRY_PREFIX = "Reconnecting..."


def read_stream_json(path: Path) -> dict:
    """Usage, cost and the first error in a Claude Code ``stream-json`` or Codex ``--json`` log."""

    stats = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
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
            if kind in ("turn.completed", "result"):
                usage = event.get("usage") or {}
                for key in ("input_tokens", "output_tokens", "cached_input_tokens"):
                    stats[key] += int(usage.get(key) or 0)
                if "reasoning_output_tokens" in usage:
                    stats["reasoning_output_tokens"] = stats.get(
                        "reasoning_output_tokens", 0
                    ) + int(usage["reasoning_output_tokens"] or 0)
            cost = event.get("total_cost_usd")
            if kind == "result" and isinstance(cost, (int, float)):
                stats["cost_usd"] = round(float(cost), 4)
            if kind == "result" and event.get("is_error"):
                stats.setdefault("provider_error", str(event.get("result"))[:1500])
            # Codex reports its own network retries as errors ("Reconnecting... 2/5") and
            # carries on; only an error it does not retry ends the game.
            message = str(event.get("message", ""))
            if kind == "error" and not message.startswith(RETRY_PREFIX):
                stats.setdefault(
                    "provider_error", str(event.get("message", event))[:1500]
                )
    return stats
