"""Play one recorded game with any provider's CLI over the game's MCP server.

The run folder gets ``run.json`` (settings), the server's ``record.json``, ``tools.jsonl`` and
``summary.json``, the CLI's ``agent.jsonl`` / ``agent.stderr.log``, and ``result.json``: the summary
plus wall time, usage and why the run stopped early (``aborted``), if it did.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from harness.prompt import OBSERVATION_VERSION
from harness.providers import get_provider
from harness.providers.base import Server, Variant

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "harness" / "serve.py"
# The rules agents play by default; its briefing is harness/briefing/mini-metro-env.md.
DEFAULT_PRESET = "mini-metro-env"
PROMPT = """Play the Mini Metro game using ONLY the mini_metro MCP tools. This is one
continuous game: maintain your plan and learn from outcomes in this conversation.
Start with observe(image=true). The MCP server instructions contain the rules and
strategy. Apply actions using act; run game time using advance. You may advance up
to 30 seconds per call, but check congestion and remember advance stops early at
new stations and weekly offers. Use your available lines and trains. Choose weekly
offers promptly. Continue until a tool returns STOP (game over or tool budget).
Do not voluntarily finish a playable game. After STOP, return a short final report.
Do not use shell, files, browsing, or unrelated tools. Do not return action JSON as
your final answer: actually play through the MCP tools.
"""
# Sent when a game cut off partway (a usage limit) is resumed in the same session: the game
# server has replayed the record, so the board is exactly where the conversation left it.
RESUME_PROMPT = """Your previous turn was cut off by a usage limit, not by the game. The same
game is still in progress exactly where you left it. Call observe to see the current state,
then keep playing with the same tools until a tool returns STOP.
"""


def play_game(
    directory: Path,
    *,
    provider: str,
    model: str | None = None,
    effort: str | None = None,
    variant: Variant = Variant(),
    seed: int = 0,
    max_calls: int = 1000,
    timeout_s: float = 3600,
    rules_preset: str = DEFAULT_PRESET,
    map_id: str | None = None,
    save_frames: bool = True,
    resume: bool = False,
    bc_checkpoint: Path | None = None,
    takeover_ms: int = 0,
) -> dict:
    """Play one game in a new ``directory`` and return its result (also ``result.json``).

    With ``resume``, continue the game already recorded in ``directory`` instead: the game
    server replays its record and the provider reopens the session it saved there. Only
    providers with ``RESUMES`` keep such a session."""

    agent = get_provider(provider)
    if resume and not agent.RESUMES:
        raise ValueError(
            f"{provider} keeps no session to reopen, so a cut-off game cannot be resumed; "
            "replay the seed from the start, or play it with --provider pi"
        )
    if resume and not (directory / "record.json").exists():
        raise ValueError(
            f"nothing to resume in {directory}: it has no record.json; start a new game instead"
        )
    model = model or agent.DEFAULT_MODEL
    effort = effort or agent.DEFAULT_EFFORT
    if model not in agent.MODELS:
        raise ValueError(
            f"model {model!r} is not pinned for {provider}; choose one of {sorted(agent.MODELS)} "
            f"(pinned in harness/providers/{agent.__module__.rsplit('.', 1)[-1]}.py)"
        )
    if effort not in agent.EFFORTS:
        raise ValueError(f"effort {effort!r}: {provider} takes one of {agent.EFFORTS}")
    if variant.extensions and provider != "pi":
        names = ", ".join(path.name for path in variant.extensions)
        raise ValueError(
            f"variant {variant.id!r} adds tools through pi extensions ({names}), which only pi "
            "loads; play it with --provider pi, or port those tools into harness/tools.py"
        )
    if type(max_calls) is not int or max_calls <= 0 or not 0 < timeout_s <= 86400:
        raise ValueError(
            f"max_calls={max_calls!r}, timeout_s={timeout_s!r}: use a positive integer call "
            "budget and 0 < timeout_s <= 86400"
        )
    directory = directory.resolve()
    if not resume:
        # Refuse existing folders: a new game must never overwrite a recorded one.
        directory.mkdir(parents=True, exist_ok=False)
    args = [str(SERVER), "--run-dir", str(directory), "--seed", str(seed)]
    args += ["--max-calls", str(max_calls), "--rules-preset", rules_preset]
    args += ["--map", map_id] if map_id else []
    args += ["--save-frames"] if save_frames else []
    args += ["--resume"] if resume else []
    if bc_checkpoint is not None:
        args += ["--bc-checkpoint", str(Path(bc_checkpoint).resolve()), "--takeover-ms", str(takeover_ms)]
    settings = {
        "provider": provider,
        "model": agent.MODELS[model],
        "model_key": model,
        "effort": effort,
        "variant": variant.id,
        "observation_version": OBSERVATION_VERSION,
        "seed": seed,
        "max_calls": max_calls,
        "timeout_s": timeout_s,
        "rules_preset": rules_preset,
        "map_id": map_id,
        **({"bc_checkpoint": str(bc_checkpoint), "takeover_ms": takeover_ms} if bc_checkpoint else {}),
    }
    if resume:
        # Keep the settings the game started with, and count the resumes.
        settings = json.loads((directory / "run.json").read_text())
        settings["resumes"] = settings.get("resumes", 0) + 1
    (directory / "run.json").write_text(json.dumps(settings, indent=2) + "\n")

    started = time.monotonic()
    failure = returncode = None
    # Where this attempt's agent events start: a resume appends to the log, and an error an
    # earlier attempt hit (the usage limit that cut it off) must not count against this one.
    log_path = directory / "agent.jsonl"
    attempt_offset = log_path.stat().st_size if resume and log_path.exists() else 0
    with tempfile.TemporaryDirectory(prefix="metro-agent-") as temporary:
        cwd = Path(temporary)
        launch = agent.launch(
            model=model,
            effort=effort,
            prompt=RESUME_PROMPT if resume else (variant.prompt or PROMPT),
            server=Server(sys.executable, tuple(args), str(cwd)),
            variant=variant,
            cwd=cwd,
        )
        env = {k: v for k, v in os.environ.items() if k not in launch.unset_env}
        env.update(launch.env)
        with (
            # A resume appends: the agent log covers the whole game across sessions.
            (directory / "agent.jsonl").open(
                "a" if resume else "w", encoding="utf-8"
            ) as output,
            (directory / "agent.stderr.log").open(
                "a" if resume else "w", encoding="utf-8"
            ) as errors,
        ):
            process = None
            try:
                process = subprocess.Popen(
                    launch.argv,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.PIPE
                    if launch.stdin is not None
                    else subprocess.DEVNULL,
                    stdout=output,
                    stderr=errors,
                    text=True,
                    start_new_session=os.name == "posix",
                )
                process.communicate(input=launch.stdin, timeout=timeout_s)
                returncode = process.returncode
                if returncode:
                    failure = (
                        f"{provider} exited with code {returncode}; inspect agent.stderr.log "
                        "and check the CLI's login and model access"
                    )
            except subprocess.TimeoutExpired:
                failure = (
                    f"wall-clock budget {timeout_s}s exhausted; this is a partial game"
                )
            except OSError as error:
                failure = (
                    f"could not run {provider}: {error}; install the CLI and log in"
                )
            finally:
                if process is not None:
                    _stop(process)

    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if not summary.get("termination"):
        failure = failure or (
            f"{provider} exited before the game server saved a terminal state; "
            "inspect agent.jsonl and agent.stderr.log"
        )
    if summary.get("termination") == "disconnected":
        failure = failure or summary.get("reason")
    # Usage covers the whole log; the provider error is this attempt's own, if any.
    stats = agent.read_events(log_path)
    stats.pop("provider_error", None)
    attempt_error = _attempt_events(agent, log_path, attempt_offset).get(
        "provider_error"
    )
    if attempt_error:
        stats["provider_error"] = attempt_error
        failure = (
            f"model provider error: {attempt_error}. The game was not played, so its "
            "score is not a result; fix the account or model access and rerun"
        )
    if summary.get("termination") in ("game_over", "tool_budget"):
        # The game ended on its own, so its score stands whatever the CLI did afterwards.
        failure = None
    result = {
        **summary,
        **settings,
        "returncode": returncode,
        "wall_seconds": round(time.monotonic() - started, 1),
        "aborted": failure,
        **stats,
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _attempt_events(agent, log_path: Path, offset: int) -> dict:
    """The provider's event stats for the part of ``log_path`` after ``offset`` bytes."""

    if not log_path.exists():
        return {}
    if offset == 0:
        return agent.read_events(log_path)
    with log_path.open("rb") as stream:
        stream.seek(offset)
        tail = stream.read()
    with tempfile.TemporaryDirectory(prefix="metro-attempt-") as temporary:
        part = Path(temporary) / "agent.jsonl"
        part.write_bytes(tail)
        return agent.read_events(part)


def _stop(process: subprocess.Popen) -> None:
    """End the CLI and everything it started (the game server included)."""

    if os.name != "posix":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        process.wait()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.killpg(process.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()
