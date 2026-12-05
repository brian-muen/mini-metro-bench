"""Play a benchmark batch: every model on every seed, through any agent CLI, until each game
has finished.

    pixi run -e dev play-batch --provider claude-code --models opus
    pixi run -e dev play-batch --provider codex --models luna,terra,sol --parallel 2

Defaults are seeds 10-14, high effort, the ``base`` harness, a
2000-call budget and no practical wall-clock cap.

A game counts only when it ended on its own (game over, or the call budget). One cut off by a
usage limit is not a result, so its folder is deleted and the seed is replayed from scratch
once the limit lifts; the runner retries every ``--limit-wait`` seconds and limits never use up
the failure allowance. Any other failure is retried ``--max-failures`` times. Finished games
are kept, so rerunning the same command only plays what is missing. A folder with no result
whose files changed in the last half hour is a game still being played by another process and
is left alone.

Games land where ``play_agent.py`` puts them; every start, limit, finish and failure is
appended to ``--log`` (default ``output/batch.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from harness.providers import PROVIDERS  # noqa: E402
from harness.run import DEFAULT_PRESET, play_game  # noqa: E402
from meta.postmortem import write_postmortem  # noqa: E402
from meta.registry import resolve_harness  # noqa: E402
from scripts.play_agent import run_folder  # noqa: E402

BENCHMARK_SEEDS = (10, 11, 12, 13, 14)
FINISHED = ("game_over", "tool_budget")
# Codex: "You've hit your usage limit ... try again at"; Claude Code: "usage limit reached",
# "5-hour limit reached ∙ resets 3pm"; API-level: 429, rate_limit_error, quota.
LIMIT_WORDS = (
    "usage limit",
    "limit reached",
    "rate limit",
    "rate_limit",
    "429",
    "quota",
    "resource_exhausted",
    "resource exhausted",
    "try again",
    "resets",
)
ACTIVE_S = (
    1800  # a folder written to this recently without a result is someone's live game
)


def is_limit(text: str | None) -> bool:
    """Whether an abort message is a usage or rate limit, which lifts by waiting."""

    lowered = (text or "").lower()
    return any(word in lowered for word in LIMIT_WORDS)


def finished(run: Path) -> dict | None:
    """The run's result if the game ended on its own, else None."""

    path = run / "result.json"
    if not path.exists():
        return None
    try:
        result = json.loads(path.read_text())
    except ValueError:
        return None
    if result.get("aborted") or result.get("termination") not in FINISHED:
        return None
    return result


def _live_elsewhere(run: Path) -> bool:
    if not run.exists() or (run / "result.json").exists():
        return False
    newest = max((p.stat().st_mtime for p in run.rglob("*") if p.is_file()), default=0)
    return time.time() - newest < ACTIVE_S


def _has_calls(run: Path) -> bool:
    """Whether ``run`` holds a started game: a record with at least one game call."""
    summary = run / "summary.json"
    if not (run / "record.json").exists() or not summary.exists():
        return False
    try:
        return (json.loads(summary.read_text()).get("tool_calls") or 0) > 0
    except ValueError:
        return False


def play_seed(
    run: Path,
    play: Callable[[Path, bool], dict],
    *,
    limit_wait_s: float,
    failure_wait_s: float,
    max_failures: int,
    log: Callable[..., None],
    sleep: Callable[[float], None] = time.sleep,
    can_resume: bool = False,
) -> dict | None:
    """Play ``run`` until it finishes; return its result, or None if it gave up or another
    process is playing it. ``play(folder, resume)`` plays one attempt.

    With ``can_resume`` (the provider keeps a session), a game cut off by a usage limit after it
    started is resumed in its own folder once the limit lifts, instead of starting over. A game
    cut off before its first call, or one that failed for another reason, starts over."""

    if result := finished(run):
        return result
    if _live_elsewhere(run):
        log(
            event="in_progress",
            why=f"{run} has no result.json but changed in the last {ACTIVE_S // 60} "
            "minutes; another process is likely playing it. Rerun once it ends.",
        )
        return None
    failures = 0
    # A game an earlier batch left cut off is picked up where it stopped.
    resume = can_resume and _has_calls(run)
    while True:
        if run.exists() and not resume:
            # A partial game is not a result, but its files are kept: move the folder aside
            # so play_game gets a fresh folder and the cut-off game can still be read.
            aside = run.with_name(
                f"{run.name}-cut-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            )
            shutil.move(str(run), str(aside))
            log(event="kept_partial", why=f"moved the cut-off game to {aside}")
        log(event="resume" if resume else "start")
        try:
            result = play(run, resume)
        except Exception as error:  # noqa: BLE001  (a crash is retried like any failure)
            result = {"aborted": f"{type(error).__name__}: {error}"}
        if finished(run) is not None:
            log(
                event="done",
                deliveries=result.get("deliveries"),
                termination=result.get("termination"),
                calls=result.get("tool_calls"),
                sim_s=round((result.get("sim_time_ms") or 0) / 1000),
            )
            return result
        why = str(result.get("aborted") or "no termination recorded")
        stderr = run / "agent.stderr.log"
        if is_limit(why) or (stderr.exists() and is_limit(stderr.read_text()[-2000:])):
            resume = can_resume and _has_calls(run)
            log(event="limit", why=why[:300], wait_s=limit_wait_s, resume=resume)
            sleep(limit_wait_s)
            continue
        resume = False
        failures += 1
        log(event="failed", why=why[:300], attempt=failures)
        if failures >= max_failures:
            log(
                event="gave_up",
                why=f"{failures} failures in a row, the last: {why[:300]}; "
                f"inspect {run}/agent.stderr.log",
            )
            return None
        sleep(failure_wait_s)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument(
        "--models", required=True, help="comma-separated model keys, e.g. opus,sonnet"
    )
    parser.add_argument("--effort", default="high")
    parser.add_argument("--variant", default="base")
    parser.add_argument(
        "--seeds", default=",".join(map(str, BENCHMARK_SEEDS)), help="comma-separated"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="games at once; more burns a usage window faster and gets games cut off",
    )
    parser.add_argument("--max-calls", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=86400, help="real seconds")
    parser.add_argument("--rules-preset", default=DEFAULT_PRESET)
    parser.add_argument("--limit-wait", type=float, default=600)
    parser.add_argument("--max-failures", type=int, default=4)
    parser.add_argument("--log", type=Path, default=ROOT / "output" / "batch.jsonl")
    args = parser.parse_args()

    agent = PROVIDERS[args.provider]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in agent.MODELS]
    if unknown:
        parser.error(
            f"models {unknown} are not pinned for {args.provider}; "
            f"choose from {sorted(agent.MODELS)}"
        )
    if args.effort not in agent.EFFORTS:
        parser.error(
            f"effort {args.effort!r} is not one of {list(agent.EFFORTS)} for {args.provider}"
        )
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    variant = resolve_harness(args.variant).variant()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    results: dict[tuple[str, int], dict | None] = {}

    def one(model: str, seed: int) -> None:
        run = run_folder(args.variant, args.provider, model, args.effort, seed)

        def log(**event):
            row = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "provider": args.provider,
                "model": model,
                "effort": args.effort,
                "variant": args.variant,
                "seed": seed,
                **event,
            }
            with lock:
                with args.log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)

        def play(folder: Path, resume: bool = False) -> dict:
            return play_game(
                folder,
                provider=args.provider,
                model=model,
                effort=args.effort,
                variant=variant,
                seed=seed,
                max_calls=args.max_calls,
                timeout_s=args.timeout,
                rules_preset=args.rules_preset,
                resume=resume,
            )

        result = play_seed(
            run,
            play,
            limit_wait_s=args.limit_wait,
            failure_wait_s=60,
            max_failures=args.max_failures,
            log=log,
            can_resume=agent.RESUMES,
        )
        if result is not None:
            try:
                write_postmortem(run)
            except Exception as error:  # noqa: BLE001  (a postmortem never costs a game)
                log(event="postmortem_failed", why=f"{type(error).__name__}: {error}")
        results[(model, seed)] = result

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        for future in [pool.submit(one, m, s) for m in models for s in seeds]:
            future.result()

    print(f"\n{'model':<10}" + "".join(f"{'seed' + str(s):>9}" for s in seeds))
    for model in models:
        row = [results.get((model, s)) for s in seeds]
        cells = [str(r["deliveries"]) if r else "-" for r in row]
        print(f"{model:<10}" + "".join(f"{c:>9}" for c in cells))
    missing = [key for key, result in results.items() if result is None]
    if missing:
        print(f"\n{len(missing)} games not finished; see {args.log}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
