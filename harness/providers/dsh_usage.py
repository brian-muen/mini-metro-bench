"""Token usage from a DeepSeek Harness session log; optional caller-priced cost.

dsh's headless stdout carries only the final answer. Its session log (``sessions/**/
session.v4.jsonl.zstd`` under ``DSH_HOME``) carries one ``usage`` block per model message, with
``inputTokens`` (uncached), ``cacheReadTokens`` and ``outputTokens``.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path


def read_session_usage(home: Path, *, price_per_million: dict | None = None) -> dict:
    """Summed usage; cost only with explicit USD input/cached/output rates per million."""

    stats: dict = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "model_calls": 0,
    }
    zstd = shutil.which("zstd")
    if zstd is None:
        raise FileNotFoundError(
            "zstd is not on PATH; install it to read dsh session logs"
        )
    for path in sorted((home / "sessions").rglob("session.v4.jsonl.zstd")):
        text = subprocess.run(
            [zstd, "-dc", str(path)], capture_output=True, text=True, check=True
        ).stdout
        for line in text.splitlines():
            event = json.loads(line)
            if event.get("type") != "assistant/message":
                continue
            stats["model_calls"] += 1
            usage = (event.get("data") or {}).get("usage") or {}
            stats["input_tokens"] += int(usage.get("inputTokens") or 0)
            stats["cached_input_tokens"] += int(usage.get("cacheReadTokens") or 0)
            stats["output_tokens"] += int(usage.get("outputTokens") or 0)
    if stats["model_calls"] and price_per_million is not None:
        stats["cost_usd"] = round(cost_usd(stats, price_per_million), 4)
    return stats


def cost_usd(stats: dict, price: dict) -> float:
    """Estimated USD using explicit input/cached/output rates per million tokens."""

    if any(
        not isinstance(price.get(key), (int, float))
        or not math.isfinite(price[key])
        or price[key] < 0
        for key in ("input", "cached", "output")
    ):
        raise ValueError(
            "input/cached/output rates must all be finite, nonnegative USD per million tokens"
        )
    return (
        stats["input_tokens"] * price["input"]
        + stats["cached_input_tokens"] * price["cached"]
        + stats["output_tokens"] * price["output"]
    ) / 1_000_000
