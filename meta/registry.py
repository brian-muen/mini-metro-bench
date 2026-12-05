"""Every harness variant, its lineage, and how each has scored; writes ``meta/variants/REGISTRY.md``.

A variant is a folder under ``meta/variants/<group>/<id>/`` (``base`` sits directly under
``variants/``) holding ``meta.json`` and optionally ``prompt.md``, pi extensions (``*.ts``) and
``tools.txt``. ``meta.json`` names the ``parent`` (another harness id, or null), the ``origin``
(builtin, seed, meta-search or manual), a one-line ``summary``, and optionally ``changes``,
``reported`` (scores measured elsewhere) and ``rationale``. Folder names are the ids and are unique.

Scores come from the run folders at ``<results>/<id>@<provider>-<model>-<effort>/<split>/seed<N>/`` that
``scripts/play_agent.py --variant <id>`` writes (read with ``dashboard_data``).

    python meta/registry.py            rewrite REGISTRY.md from meta.json and the runs
    python meta/registry.py --check    validate meta.json only (what the tests run)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):  # run as a script: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.providers.base import Variant  # noqa: E402

HARNESSES = Path(__file__).with_name("variants")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "output" / "meta" / "results"
ORIGINS = ("builtin", "seed", "meta-search", "manual")


@dataclass
class Harness:
    id: str
    folder: Path
    parent: str | None
    origin: str
    summary: str
    changes: list[str] = field(default_factory=list)
    reported: list[dict] = field(default_factory=list)
    rationale: str = ""

    def variant(self) -> Variant:
        """What ``harness.run.play_game`` needs to play this harness with any provider."""
        prompt = self.prompt.read_text(encoding="utf-8") if self.prompt else None
        return Variant(self.id, prompt, self.extensions, self.tools, self.folder)

    @property
    def prompt(self) -> Path | None:
        path = self.folder / "prompt.md"
        return path if path.exists() else None

    @property
    def extensions(self) -> tuple[Path, ...]:
        return tuple(sorted(self.folder.glob("*.ts")))

    @property
    def tools(self) -> tuple[str, ...]:
        path = self.folder / "tools.txt"
        if not path.exists():
            return ()
        return tuple(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )


def load_harnesses(directory: Path = HARNESSES) -> dict[str, Harness]:
    """Every harness folder (one holding ``meta.json``), checked for a usable lineage."""

    found: dict[str, Harness] = {}
    for meta_path in sorted(directory.rglob("meta.json")):
        folder = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"{meta_path} is not valid JSON: {error}") from None
        for key in ("origin", "summary"):
            if not isinstance(meta.get(key), str) or not meta[key]:
                raise ValueError(
                    f"{meta_path} needs a non-empty {key!r} string; see meta/registry.py"
                )
        if meta["origin"] not in ORIGINS:
            raise ValueError(
                f"{meta_path} has origin {meta['origin']!r}; use one of {', '.join(ORIGINS)}"
            )
        if folder.name in found:
            raise ValueError(
                f"harness id {folder.name!r} is used by both {found[folder.name].folder} and {folder}; "
                "folder names are harness ids and must be unique"
            )
        if any(folder.glob("*.ts")) and not (folder / "tools.txt").exists():
            raise ValueError(
                f"{folder} has pi extensions but no tools.txt; list the tools they register, one per line"
            )
        found[folder.name] = Harness(
            id=folder.name,
            folder=folder,
            parent=meta.get("parent"),
            origin=meta["origin"],
            summary=meta["summary"],
            changes=list(meta.get("changes") or []),
            reported=list(meta.get("reported") or []),
            rationale=meta.get("rationale") or "",
        )
    for harness in found.values():
        if harness.parent is not None and harness.parent not in found:
            raise ValueError(
                f"{harness.folder}/meta.json names parent {harness.parent!r}, which is not a harness; "
                f"known ids: {', '.join(sorted(found))}"
            )
    return found


def resolve_harness(name: str, directory: Path = HARNESSES) -> Harness:
    harnesses = load_harnesses(directory)
    if name not in harnesses:
        raise ValueError(
            f"unknown harness {name!r}; known: {', '.join(sorted(harnesses))} "
            "(a harness is a folder with meta.json under meta/variants/)"
        )
    return harnesses[name]


def _children(harnesses: dict[str, Harness]) -> dict[str | None, list[str]]:
    children: dict[str | None, list[str]] = {}
    for harness in harnesses.values():
        children.setdefault(harness.parent, []).append(harness.id)
    for ids in children.values():
        ids.sort()
    return children


def _tree(harnesses: dict[str, Harness]) -> list[str]:
    children = _children(harnesses)
    lines: list[str] = []

    def walk(node: str, depth: int) -> None:
        h = harnesses[node]
        lines.append(f"{'  ' * depth}- **{h.id}** ({h.origin}): {h.summary}")
        for child in children.get(node, []):
            walk(child, depth + 1)

    for root in children.get(None, []):
        walk(root, 0)
    return lines


def _score_rows(results: Path) -> list[dict]:
    if not results.exists():
        return []
    from meta.dashboard_data import list_runs

    return list_runs(results)


def _results_table(harnesses: dict[str, Harness], rows: list[dict]) -> list[str]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (
            row["harness"],
            row.get("model") or "?",
            row.get("thinking") or "?",
            row.get("observation", 1),
        )
        groups.setdefault(key, []).append(row)
    if not groups:
        return ["No runs found."]
    out = [
        "| Harness | Model | Thinking | Obs | Seeds (delivered) | Mean of finished | Cost |",
        "|---|---|---|---|---|---|---|",
    ]
    order = list(harnesses)
    for key in sorted(
        groups, key=lambda k: (order.index(k[0]) if k[0] in order else 99, k)
    ):
        runs = sorted(groups[key], key=lambda r: (r.get("split") or "", r["seed"]))
        seeds = ", ".join(
            f"{r['seed']}: {r['deliveries']}"
            + ("" if r["status"] == "game over" else f" ({r['status']})")
            for r in runs
        )
        finished = [r["deliveries"] for r in runs if r["status"] == "game over"]
        cost = sum(r.get("cost_usd") or 0 for r in runs)
        name = key[0] if key[0] in harnesses else f"{key[0]} (unregistered)"
        out.append(
            f"| {name} | {key[1]} | {key[2]} | {key[3]} | {seeds} | "
            f"{round(mean(finished)) if finished else '–'} | ${cost:.2f} |"
        )
    return out


def failure_table(rows: list[dict], results: Path) -> list[str]:
    """How finished games ended, per harness, model, thinking and observation (meta/postmortem.py)."""

    from collections import Counter

    from meta.postmortem import load_postmortem

    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        run = results / row.get("name", "")
        if (
            not row.get("name")
            or row.get("status") != "game over"
            or not (run / "tools.jsonl").exists()
        ):
            continue
        report = load_postmortem(run)
        if report.get("ended"):
            key = (
                row["harness"],
                row.get("model") or "?",
                row.get("thinking") or "?",
                row.get("observation", 1),
            )
            groups.setdefault(key, []).append(report)
    if not groups:
        return ["No finished games with a tool log."]
    out = [
        "| Harness | Model | Thinking | Obs | Games | How they ended | Faults at the end | Median longest line |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(groups):
        reports = groups[key]
        ends = Counter(r["category"] for r in reports)
        flags = Counter(f for r in reports for f in r["flags"])
        longest = sorted(r["network"]["longest_line"] for r in reports)[
            len(reports) // 2
        ]
        out.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(reports)} | "
            + ", ".join(f"{c} {n}" for c, n in ends.most_common())
            + " | "
            + (", ".join(f"{f} {n}" for f, n in flags.most_common()) or "–")
            + f" | {longest} |"
        )
    return out


def render(harnesses: dict[str, Harness], rows: list[dict], results: Path) -> str:
    lines = [
        "# Harness registry",
        "",
        f"Generated by `python meta/registry.py` on {time.strftime('%Y-%m-%d')}. Do not edit by hand: "
        "change a harness's `meta.json` (or play more games) and rerun it.",
        "",
        "## Adding a variant",
        "",
        "1. Copy the parent's folder to `meta/variants/manual/<new-id>/` (ids are folder names and must be unique).",
        "2. Change the copy. Keep the change to one idea so the comparison with the parent means something.",
        "3. Write its `meta.json`: `parent`, `origin` (`manual`), a one-line `summary`, `changes` (a list) and the hypothesis as `rationale`.",
        "4. Play it: `pixi run python scripts/play_agent.py --variant <new-id> --provider <name> --model <key> --seed <N>`. Runs land in "
        "`output/meta/results/<new-id>@<provider>-<model>-<effort>/<split>/seed<N>/` and show up in the dashboard and below.",
        "5. Rerun this script.",
        "",
        "## Lineage",
        "",
        *_tree(harnesses),
        "",
        "## Harnesses",
        "",
        "| Id | Parent | Origin | Folder | Tools added |",
        "|---|---|---|---|---|",
    ]
    for h in harnesses.values():
        folder = (
            h.folder.relative_to(ROOT) if h.folder.is_relative_to(ROOT) else h.folder
        )
        lines.append(
            f"| {h.id} | {h.parent or '–'} | {h.origin} | `{folder}` | {', '.join(h.tools) or '–'} |"
        )
    detailed = [h for h in harnesses.values() if h.changes]
    if detailed:
        lines += ["", "### Changes from the parent", ""]
        for h in detailed:
            lines.append(f"**{h.id}** (from {h.parent}):")
            lines += [f"- {change}" for change in h.changes]
            lines.append("")
    shown = results.relative_to(ROOT) if results.is_relative_to(ROOT) else results
    lines += [
        "",
        f"## Results on this machine (`{shown}`)",
        "",
        "One row per harness, model, thinking level and observation version (Obs: 1 before train "
        "positions, 2 with them; see `OBSERVATION_VERSION` in `harness/prompt.py`). The mean counts "
        "only games that reached game over.",
        "",
        *_results_table(harnesses, rows),
        "",
        "## How games ended",
        "",
        "From each finished game's post-mortem (`meta/postmortem.py`, saved as `postmortem.json` in its run "
        "folder). The ending names the station that overcrowded last: on no line, on one line of 11+ stations, "
        "one of 8+ stations overcrowding at once (collapse), on one shorter line, or on two or more lines.",
        "",
        *failure_table(rows, results),
        "",
        "## Reported results",
        "",
        "Scores recorded in `meta.json` from runs that are not on this machine (the meta-harness search).",
        "",
        "| Harness | Model | Split | Mean | Seeds | Source |",
        "|---|---|---|---|---|---|",
    ]
    for h in harnesses.values():
        for r in h.reported:
            seeds = ", ".join(str(s) for s in r.get("seeds", [])) or "–"
            lines.append(
                f"| {h.id} | {r.get('model', '?')} | {r.get('split', '?')} | {r.get('mean', '?')} | {seeds} | {r.get('source', '')} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=HARNESSES / "REGISTRY.md")
    parser.add_argument(
        "--check", action="store_true", help="validate meta.json files and exit"
    )
    args = parser.parse_args()
    harnesses = load_harnesses()
    if args.check:
        print(f"{len(harnesses)} harnesses OK")
        return
    args.out.write_text(
        render(harnesses, _score_rows(args.results), args.results), encoding="utf-8"
    )
    print(f"wrote {args.out} ({len(harnesses)} harnesses)")


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    main()
