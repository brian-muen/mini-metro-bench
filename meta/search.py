"""Meta-harness loop state and scoring. Candidates are pi extensions, so pi plays every game.

Everything lives under ``output/meta`` and is resumable: a finished game keeps its ``result.json``
and is never replayed, and every seed score and proposal is appended to ``log.jsonl``.

    scripts/meta_search.py init                    copy the seed variants in as round 0
    scripts/meta_search.py score ID [ID ...] --split tune   play every missing game at once
    scripts/meta_search.py propose ID --parent P ...   register a candidate and log its rationale
    scripts/meta_search.py table                   every candidate's score on every split
"""

from __future__ import annotations

import argparse
import difflib
import fcntl
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from harness.providers.base import Variant
from harness.run import play_game
from meta.postmortem import write_postmortem

ROOT = Path(__file__).resolve().parents[1]
SEED_HARNESSES = Path(__file__).with_name("variants") / "seeds"
PROVIDER = "pi"
EFFORT = "low"  # every candidate is scored at the same effort
META = ROOT / "output" / "meta"
SPLITS = {"tune": [1, 2, 3], "heldout": [4, 5, 6], "test": [7, 8, 9]}
MAX_CALLS = 2000  # a safety stop only: games are played to game over
WORKERS = 3
TIMEOUT_S = 7200


def log(event: str, **fields: object) -> None:
    META.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
    with (META / "log.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def candidate_dir(candidate: str) -> Path:
    path = META / "candidates" / candidate
    if not (path / "prompt.md").exists():
        known = sorted(p.name for p in (META / "candidates").glob("*"))
        raise FileNotFoundError(
            f"no candidate {candidate!r} at {path}/prompt.md; known: {known}. "
            "Create one with `scripts/meta_search.py propose`, or `scripts/meta_search.py init` for the seeds."
        )
    return path


def init() -> None:
    for seed in sorted(SEED_HARNESSES.glob("*")):
        target = META / "candidates" / seed.name
        if target.exists():
            continue
        target.mkdir(parents=True)
        shutil.copy(seed / "prompt.md", target / "prompt.md")
        (target / "meta.json").write_text(
            json.dumps(
                {"parent": None, "round": 0, "rationale": "seed harness"}, indent=2
            )
        )
        log("seed", candidate=seed.name)


MAX_FILE_BYTES = 200_000
HARNESS_SUFFIXES = {".md", ".txt", ".ts", ".js", ".py", ".json"}


def harness_files(folder: Path) -> dict[str, str]:
    """A harness is the files in its folder: prompt.md, pi extensions (*.ts), helper scripts and data."""
    files = {}
    for path in sorted(folder.iterdir()):
        if path.name == "meta.json" or not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix not in HARNESS_SUFFIXES or path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(
                f"{path}: harness files must be text ({sorted(HARNESS_SUFFIXES)}) under {MAX_FILE_BYTES} bytes"
            )
        files[path.name] = path.read_text(encoding="utf-8")
    return files


def propose(
    candidate: str, parent: str, source: Path, rationale: str, round_: int
) -> None:
    """Register ``source`` (a folder holding the harness files) as a child of ``parent``."""
    files = harness_files(source)
    if "prompt.md" not in files:
        raise FileNotFoundError(
            f"{source}/prompt.md is missing; a candidate needs its prompt, plus optional *.ts "
            "extensions and a tools.txt naming the tools they register"
        )
    if any(name.endswith(".ts") for name in files) and "tools.txt" not in files:
        raise FileNotFoundError(
            f"{source} has extensions but no tools.txt; list the tool names they register, one per line, "
            "so the runner enables them"
        )
    target = META / "candidates" / candidate
    if target.exists():
        raise FileExistsError(
            f"candidate {candidate!r} already exists at {target}; pick a new id (a proposal never overwrites)"
        )
    before = harness_files(candidate_dir(parent))
    target.mkdir(parents=True)
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    (target / "meta.json").write_text(
        json.dumps(
            {"parent": parent, "round": round_, "rationale": rationale}, indent=2
        )
    )
    diff = "".join(
        line
        for name in sorted(set(before) | set(files))
        for line in difflib.unified_diff(
            before.get(name, "").splitlines(True),
            files.get(name, "").splitlines(True),
            f"{parent}/{name}",
            f"{candidate}/{name}",
        )
    )
    log(
        "proposal",
        candidate=candidate,
        parent=parent,
        round=round_,
        rationale=rationale,
        files=sorted(files),
        diff=diff,
    )


def extra_tools(candidate: str) -> list[str]:
    """Tool names a candidate's own extensions register, one per line in ``tools.txt``."""
    path = candidate_dir(candidate) / "tools.txt"
    return path.read_text().split() if path.exists() else []


def play(candidate: str, split: str, seed: int, model: str = "luna") -> dict:
    tag = f"{candidate}@{PROVIDER}-{model}-{EFFORT}"
    run = META / "results" / tag / split / f"seed{seed}"
    done = run / "result.json"
    if done.exists():
        cached = json.loads(done.read_text())
        played = json.loads((run / "run.json").read_text()).get("max_calls")
        # A game that ended on its own is final whatever the cap was; only cut-off games replay.
        if cached.get("tool_calls") and (
            cached.get("termination") != "tool_budget" or played == MAX_CALLS
        ):
            return cached
        if cached.get("tool_calls"):
            log(
                "invalidated",
                candidate=tag,
                split=split,
                seed=seed,
                why=f"played with a {played}-call cap; replaying to game over",
            )
            shutil.rmtree(run)
            return play(candidate, split, seed, model)
        log(
            "invalidated",
            candidate=tag,
            split=split,
            seed=seed,
            why="no tool calls; replaying",
        )
    if run.exists():  # an interrupted game: start it over
        shutil.rmtree(run)
    folder = candidate_dir(candidate)
    result = play_game(
        run,
        provider=PROVIDER,
        model=model,
        effort=EFFORT,
        variant=Variant(
            candidate,
            (folder / "prompt.md").read_text(encoding="utf-8"),
            tuple(sorted(folder.glob("*.ts"))),
            tuple(extra_tools(candidate)),
            folder,
        ),
        seed=seed,
        max_calls=MAX_CALLS,
        timeout_s=TIMEOUT_S,
        save_frames=True,
    )
    if (run / "summary.json").exists():
        try:
            write_postmortem(run)
        except Exception as error:  # noqa: BLE001  (a diagnosis must not cost the game)
            (run / "postmortem.error.txt").write_text(
                f"{type(error).__name__}: {error}\n"
            )
    if (result.get("aborted") or "").startswith("model provider error"):
        shutil.rmtree(
            run, ignore_errors=True
        )  # not a played game: never cache or score it
        log(
            "provider_error",
            candidate=tag,
            split=split,
            seed=seed,
            error=result["aborted"],
        )
        raise RuntimeError(f"{tag} {split} seed {seed}: {result['aborted']}")
    log(
        "seed_score",
        candidate=tag,
        split=split,
        seed=seed,
        deliveries=result.get("deliveries"),
        tool_calls=result.get("tool_calls"),
        rejected_actions=result.get("rejected_actions"),
        termination=result.get("termination"),
        aborted=result.get("aborted"),
    )
    return result


class Limiter:
    """Games allowed at once: halves on a rate limit, grows by one after each clean game.

    The provider's limit is not published, so this finds it: start moderate, back off hard when
    a game is refused, and creep back up once calls succeed again.
    """

    def __init__(self, start: int, maximum: int) -> None:
        self.limit, self.maximum, self.active = start, maximum, 0
        self.last_cut = 0.0
        self.cond = threading.Condition()

    def acquire(self) -> None:
        with self.cond:
            self.cond.wait_for(lambda: self.active < self.limit)
            self.active += 1

    def release(self, rate_limited: bool) -> None:
        with self.cond:
            self.active -= 1
            if rate_limited:
                # Several games refused together are one event: cut once per half minute.
                if time.monotonic() - self.last_cut > 30:
                    self.limit = max(2, self.limit // 2)
                    self.last_cut = time.monotonic()
                    log("concurrency", limit=self.limit, why="rate limited")
            elif self.limit < self.maximum:
                self.limit += 1
            self.cond.notify_all()


def is_rate_limit(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "rate limit" in text or "overloaded" in text


def is_transient(error: Exception) -> bool:
    """A provider hiccup (dropped connection, 5xx) worth one more try, without backing off."""
    text = str(error).lower()
    return any(
        w in text
        for w in (
            "terminated",
            "timeout",
            "timed out",
            "(500",
            "(502",
            "(503",
            "(504",
            "econnreset",
            "connection error",
        )
    )


def play_with_retries(
    limiter: Limiter, candidate: str, split: str, seed: int, model: str
) -> dict:
    for attempt in range(1, 9):
        limiter.acquire()
        try:
            result = play(candidate, split, seed, model)
        except RuntimeError as error:
            limited = is_rate_limit(error)
            limiter.release(limited)
            if not (limited or is_transient(error)):
                raise
            time.sleep(min(120, 20 * attempt))
            continue
        limiter.release(False)
        return result
    raise RuntimeError(
        f"{candidate} {split} seed {seed}: rate limited on 8 attempts; lower --workers or wait, then rerun (finished games are kept)"
    )


def score_many(
    candidates: list[str], split: str, model: str = "luna", workers: int = WORKERS
) -> list[dict]:
    """Play every missing (candidate, seed) game of ``split`` in one pool, all at once."""
    META.mkdir(parents=True, exist_ok=True)
    lock = (META / ".scorer.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        raise RuntimeError(
            f"another scorer already holds {META}/.scorer.lock ({lock.read().strip() or 'unknown holder'}); "
            "two scorers would overwrite each other's games. Wait for it to finish, or stop it, then rerun"
        ) from None
    lock.seek(0)
    lock.truncate()
    lock.write(
        f"pid {os.getpid()} scoring {candidates} on {split} since {time.strftime('%H:%M:%S')}"
    )
    lock.flush()
    seeds = SPLITS[split]
    tasks = [(c, s) for c in candidates for s in seeds]
    limiter = Limiter(min(6, workers), workers)
    with ThreadPoolExecutor(len(tasks)) as pool:
        results = list(
            pool.map(
                lambda t: play_with_retries(limiter, t[0], split, t[1], model), tasks
            )
        )
    rows = []
    for index, candidate in enumerate(candidates):
        games = results[index * len(seeds) : (index + 1) * len(seeds)]
        values = [r.get("deliveries") or 0 for r in games]
        row = {
            "candidate": f"{candidate}@{PROVIDER}-{model}-{EFFORT}",
            "split": split,
            "mean": round(mean(values), 2),
            "deliveries": values,
            "aborted": [r["aborted"] for r in games if r.get("aborted")],
        }
        log("candidate_score", **row)
        rows.append(row)
    return rows


def table() -> list[dict]:
    latest: dict[tuple[str, str], dict] = {}
    for line in (META / "log.jsonl").open():
        row = json.loads(line)
        if row["event"] == "candidate_score":
            latest[(row["candidate"], row["split"])] = row
    return [latest[key] for key in sorted(latest)]


def game_stats() -> dict[tuple[str, str], list[dict]]:
    """Per game: tool calls, model tokens (input + cached + output) and cost, from its pi trace."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for run in sorted((META / "results").glob("*/*/seed*")):
        trace, summary = run / "agent.jsonl", run / "summary.json"
        if not (trace.exists() and (run / "result.json").exists()):
            continue
        tokens, cost = 0, 0.0
        for line in trace.open():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            message = event.get("message") or {}
            if (
                event.get("type") == "message_end"
                and message.get("role") == "assistant"
            ):
                usage = message.get("usage") or {}
                tokens += usage.get("totalTokens") or 0
                cost += (usage.get("cost") or {}).get("total") or 0.0
        calls = json.loads(summary.read_text()).get("tool_calls") or 0
        key = (run.parents[1].name, run.parent.name)
        grouped.setdefault(key, []).append(
            {"calls": calls, "tokens": tokens, "cost": cost}
        )
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    p = sub.add_parser("score")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--workers", type=int, default=15, help="games played at once")
    p.add_argument("--split", choices=list(SPLITS), default="tune")
    p.add_argument(
        "--model",
        default="luna",
        help="a model key pinned in harness/providers/pi.py (luna, sol, haiku, sonnet, opus)",
    )
    p = sub.add_parser("propose")
    p.add_argument("candidate")
    p.add_argument("--parent", required=True)
    p.add_argument(
        "--dir",
        type=Path,
        required=True,
        help="folder with prompt.md, optional *.ts and tools.txt",
    )
    p.add_argument("--rationale", required=True)
    p.add_argument("--round", type=int, required=True)
    sub.add_parser("table")
    args = parser.parse_args()
    if args.command == "init":
        init()
    elif args.command == "score":
        for row in score_many(args.candidates, args.split, args.model, args.workers):
            print(json.dumps(row))
    elif args.command == "propose":
        propose(args.candidate, args.parent, args.dir, args.rationale, args.round)
    else:
        stats = game_stats()
        for row in table():
            games = stats.get((row["candidate"], row["split"]), [])
            if games:
                calls = [g["calls"] for g in games]
                tokens = [g["tokens"] for g in games]
                usd = sum(g["cost"] for g in games)
                extra = (
                    f"  calls={calls} mean {mean(calls):.0f}"
                    f"  tokens/game={mean(tokens) / 1000:.0f}k  ${usd:.2f} total"
                    f"  {row['mean'] / mean(calls):.2f} delivered/call"
                )
            else:
                extra = ""
            print(
                f"{row['candidate']:<22}{row['split']:<8}mean={row['mean']:<8}{row['deliveries']}{extra}"
            )


if __name__ == "__main__":
    sys.exit(main())
