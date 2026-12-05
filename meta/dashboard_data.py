"""Read pi harness run folders for the dashboard (``meta/dashboard.py``).

Runs live at ``<results>/<variant>@<provider>-<model>-<effort>/<split>/seed<N>/``. Each holds the game
server's ``run.json``, ``tools.jsonl`` (one row per game call), ``summary.json`` and
``frames/turn<NNNN>.png``, pi's event stream ``agent.jsonl``, and the runner's final
``result.json``. A run's name is ``<variant>@<provider>-<model>-<effort>/<split>/seed<N>``.

The model's tool calls and the game calls are tied together here. A harness tool (such as
``step``) can make many game calls and a refused one makes none, so a tool call owns the game
calls up to and including the first one whose state text appears in the tool's result.

Nothing is written, and only real (non-link) paths inside the results root are read.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from statistics import mean
from typing import Any

# A run with no summary verdict and no file change for this long is reported as stopped.
# Above the game server's 600 s call timeout, so a slow model reply never looks stopped.
STALE_AFTER_S = 660
FRAME_NAME = re.compile(r"^turn\d{4}\.png$")
_SEGMENT = re.compile(r"^[A-Za-z0-9._@-]+$")
_SEED = re.compile(r"^seed(\d+)$")
_FEEDBACK = re.compile(r"^(ACCEPTED|REJECTED): (.*)$")
_TERMINAL = {
    "game_over": "game over",
    "tool_budget": "capped",
    "disconnected": "aborted",
}
# Parsed files, keyed by path and invalidated when the file's size or mtime changes.
_CACHE: dict[tuple[str, str], tuple[tuple[int, int], Any]] = {}
_CACHE_LIMIT = 512


def plain(path: Path) -> bool:
    """True for a real (non-link) file or directory, so nothing outside the results root
    can be reached through a symlink or Windows junction planted inside it."""

    return path.exists() and not path.is_symlink() and not path.is_junction()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not plain(path):
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return value if isinstance(value, dict) else None


def _cached(path: Path, kind: str, parse) -> Any:
    """``parse(path)``, reused until the file changes; ``parse(None)`` for a missing file."""

    if not plain(path):
        return parse(None)
    stat = path.stat()
    key, stamp = (str(path), kind), (stat.st_size, stat.st_mtime_ns)
    hit = _CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    value = parse(path)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = (stamp, value)
    return value


def _jsonl(path: Path | None) -> list[dict[str, Any]]:
    """The file's JSON objects; a half-written last line or a stray value is skipped."""

    if path is None:
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def _children(path: Path, pattern: re.Pattern) -> list[Path]:
    if not (plain(path) and path.is_dir()):
        return []
    return sorted(
        p for p in path.iterdir() if plain(p) and p.is_dir() and pattern.match(p.name)
    )


def run_dirs(root: Path) -> list[Path]:
    return [
        seed
        for tag in _children(root, _SEGMENT)
        for split in _children(tag, _SEGMENT)
        for seed in _children(split, _SEED)
    ]


def _parse_usage(path: Path | None) -> tuple[float | None, int]:
    cost, tokens, seen = 0.0, 0, False
    for event in _jsonl(path):
        message = event.get("message")
        total = event.get("total_cost_usd")
        if event.get("type") == "result" and isinstance(total, (int, float)):
            # Claude Code (claude -p --output-format stream-json) ends with one result event.
            usage = event.get("usage") or {}
            tokens += sum(
                int(usage.get(key) or 0)
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                )
            )
            cost, seen = cost + total, True
            continue
        if event.get("type") != "message_end" or not isinstance(message, dict):
            continue
        if message.get("role") != "assistant":
            continue
        usage = message.get("usage") or {}
        tokens += usage.get("totalTokens") or 0
        total = (usage.get("cost") or {}).get("total")
        if isinstance(total, (int, float)):
            cost, seen = cost + total, True
    return (round(cost, 4) if seen else None), tokens


def _status(run_dir: Path, summary: dict[str, Any], final: bool, now: float) -> str:
    if summary.get("aborted"):
        return "aborted"
    if summary.get("game_over"):
        return "game over"
    termination = summary.get("termination")
    if termination:
        return _TERMINAL.get(termination, "stopped")
    if final:  # the runner returned without the game reaching a verdict
        return "stopped"
    newest = max(
        (
            p.stat().st_mtime
            for p in (run_dir / "tools.jsonl", run_dir / "agent.jsonl", run_dir)
            if plain(p)
        ),
        default=0.0,
    )
    return "running" if now - newest < STALE_AFTER_S else "stopped"


def _list_frames(frames: Path | None) -> frozenset[str]:
    if frames is None or not frames.is_dir():
        return frozenset()
    return frozenset(
        p.name for p in frames.iterdir() if FRAME_NAME.match(p.name) and plain(p)
    )


def _frame_names(run_dir: Path) -> frozenset[str]:
    # A folder's mtime changes when a frame is added, so the listing is cached on it.
    return _cached(run_dir / "frames", "frames", _list_frames)


def describe_run(run_dir: Path, now: float | None = None) -> dict[str, Any]:
    tag, split = run_dir.parent.parent.name, run_dir.parent.name
    meta = _read_json(run_dir / "run.json") or {}
    result = _read_json(run_dir / "result.json")
    # The runner's result.json is the final word, including any abort reason.
    summary = {**(_read_json(run_dir / "summary.json") or {}), **(result or {})}
    cost, tokens = _cached(run_dir / "agent.jsonl", "usage", _parse_usage)
    now = time.time() if now is None else now
    return {
        "name": f"{tag}/{split}/{run_dir.name}",
        "harness": tag.split("@")[0],
        "split": split,
        # Runs before the version was recorded were all played on observation 1.
        "observation": meta.get("observation_version", 1),
        "model": meta.get("model") or summary.get("model"),
        "thinking": meta.get("effort"),
        "seed": meta.get("seed", summary.get("seed")),
        "map": summary.get("map_id"),
        "rules_preset": meta.get("rules_preset") or summary.get("rules_preset"),
        "status": _status(run_dir, summary, result is not None, now),
        "aborted": summary.get("aborted"),
        "calls": summary.get("tool_calls", 0) or 0,
        "deliveries": summary.get("deliveries", 0) or 0,
        "sim_time_ms": summary.get("sim_time_ms", 0) or 0,
        "rejected": summary.get("rejected_actions", 0) or 0,
        "wall_seconds": summary.get("wall_seconds"),
        "cost_usd": cost,
        "tokens": tokens,
        "frames": len(_frame_names(run_dir)),
        "updated": max(
            (p.stat().st_mtime for p in (run_dir, run_dir / "tools.jsonl") if plain(p)),
            default=0.0,
        ),
    }


def list_runs(root: Path, now: float | None = None) -> list[dict[str, Any]]:
    """Every run under ``root``, most recently active first."""

    rows = [describe_run(p, now) for p in run_dirs(root)]
    return sorted(rows, key=lambda r: r["updated"], reverse=True)


def group_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per harness, model, thinking level and split: each seed's score and the mean
    over finished games."""

    groups: dict[tuple, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["name"]):
        key = (row["harness"], row["model"], row["thinking"], row["split"])
        group = groups.setdefault(
            key,
            dict(
                zip(("harness", "model", "thinking", "split"), key),
                games=[],
                cost_usd=None,
            ),
        )
        group["games"].append(
            {k: row[k] for k in ("name", "seed", "deliveries", "status")}
        )
        if row["cost_usd"] is not None:
            group["cost_usd"] = round((group["cost_usd"] or 0.0) + row["cost_usd"], 4)
    for group in groups.values():
        finished = [
            g["deliveries"] for g in group["games"] if g["status"] == "game over"
        ]
        group["games"].sort(key=lambda g: (g["seed"] is None, g["seed"]))
        group["finished"] = len(finished)
        group["mean"] = round(mean(finished), 1) if finished else None
    return sorted(
        groups.values(), key=lambda g: (g["harness"], g["split"], g["model"] or "")
    )


def resolve_run(root: Path, name: str) -> Path | None:
    """The run directory for ``<tag>/<split>/seed<N>``, or None if it is not exactly that."""

    parts = name.split("/")
    if (
        len(parts) != 3
        or not all(_SEGMENT.match(p) for p in parts[:2])
        or not _SEED.match(parts[2])
    ):
        return None
    path = root
    for part in parts:
        path = path / part
        if not plain(path):
            return None
    resolved = path.resolve()
    if resolved.parents[2] != root.resolve() or not resolved.is_dir():
        return None
    return resolved


def _parse_steps(path: Path | None) -> list[dict[str, Any]]:
    """Each assistant message with its thinking, text, usage and tool calls (with results)."""

    steps, by_id = [], {}
    for event in _jsonl(path):
        message = event.get("message")
        if event.get("type") != "message_end" or not isinstance(message, dict):
            continue
        content = message.get("content")
        if message.get("role") == "assistant" and isinstance(content, list):
            usage = message.get("usage") or {}
            blocks = [b for b in content if isinstance(b, dict)]
            step = {
                "index": len(steps),
                "timestamp": message.get("timestamp"),
                "thinking": "\n\n".join(
                    b.get("thinking") or ""
                    for b in blocks
                    if b.get("type") == "thinking"
                ).strip(),
                "text": "\n\n".join(
                    b.get("text") or "" for b in blocks if b.get("type") == "text"
                ).strip(),
                "tokens": usage.get("totalTokens") or 0,
                "cost_usd": (usage.get("cost") or {}).get("total"),
                "error": message.get("errorMessage"),
                "tools": [],
            }
            for block in blocks:
                if block.get("type") == "toolCall":
                    tool = {
                        "name": block.get("name"),
                        "arguments": block.get("arguments"),
                        "text": None,
                        "is_error": False,
                    }
                    step["tools"].append(tool)
                    by_id[block.get("id")] = tool
            steps.append(step)
        elif message.get("role") == "toolResult" and message.get("toolCallId") in by_id:
            tool = by_id[message["toolCallId"]]
            parts = content if isinstance(content, list) else []
            tool["text"] = "\n".join(
                b.get("text") or ""
                for b in parts
                if isinstance(b, dict) and b.get("type") == "text"
            )
            tool["is_error"] = bool(message.get("isError"))
    return steps


def _call_row(row: dict[str, Any], frames: frozenset[str]) -> dict[str, Any]:
    call = row.get("call", 0)
    lines = (row.get("state_text") or "").splitlines()
    feedback = [
        {"ok": m[1] == "ACCEPTED", "text": m[2]}
        for m in map(_FEEDBACK.match, lines)
        if m
    ]
    frame = f"turn{call:04d}.png" if isinstance(call, int) else None
    return {
        "call": call,
        "name": row.get("name"),
        "arguments": row.get("arguments"),
        "error": lines[0] if row.get("error") and lines else None,
        "wait_ms": row.get("wait_ms"),
        "duration_ms": row.get("duration_ms"),
        "sim_time_ms": row.get("sim_time_ms", 0) or 0,
        "deliveries": row.get("deliveries", 0) or 0,
        "game_over": bool(row.get("game_over")),
        "feedback": feedback,
        "frame": frame if frame in frames else None,
        "step": None,
    }


def load_timeline(run_dir: Path) -> dict[str, Any]:
    """The run's game calls and model steps, tied together; full texts are kept out
    (see ``call_text`` and ``tool_text``)."""

    rows = _cached(run_dir / "tools.jsonl", "rows", _jsonl)
    steps = _cached(run_dir / "agent.jsonl", "steps", _parse_steps)
    frames = _frame_names(run_dir)
    calls = [_call_row(r, frames) for r in rows]
    texts = [(r.get("state_text") or "").strip() for r in rows]
    out_steps, i = [], 0
    for step in steps:
        tools = []
        for tool in step["tools"]:
            text, owned = tool["text"], None
            if text is not None:
                j = i
                while j < len(rows) and not (texts[j] and texts[j] in text):
                    j += 1
                if j < len(rows):
                    owned = [calls[i]["call"], calls[j]["call"]]
                    for call in calls[i : j + 1]:
                        call["step"] = step["index"]
                    i = j + 1
            first = (text or "").strip().splitlines()
            tools.append(
                {
                    "name": tool["name"],
                    "arguments": tool["arguments"],
                    "is_error": tool["is_error"],
                    "pending": text is None,
                    "summary": first[0][:240] if first else "",
                    "calls": owned,
                }
            )
        out_steps.append(
            {k: v for k, v in step.items() if k != "tools"} | {"tools": tools}
        )
    return {"calls": calls, "steps": out_steps}


def call_text(run_dir: Path, call: int) -> str | None:
    """The full state text the game returned for one call, or None if there is no such call."""

    rows = _cached(run_dir / "tools.jsonl", "rows", _jsonl)
    return next(
        (r.get("state_text") or "" for r in rows if r.get("call") == call), None
    )


def tool_text(run_dir: Path, step: int, tool: int) -> str | None:
    """The full result the model got for one tool call, or None if there is no such call."""

    steps = _cached(run_dir / "agent.jsonl", "steps", _parse_steps)
    if not (0 <= step < len(steps) and 0 <= tool < len(steps[step]["tools"])):
        return None
    return steps[step]["tools"][tool]["text"] or ""
