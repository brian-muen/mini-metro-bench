"""Flag proposers and candidates that touch the game when they should not.

``audit_transcript`` scans a proposer subagent's transcript for commands that start games, load the
simulator or run the scorer; ``audit_candidate`` scans a candidate's files for network, process,
simulator or file access outside its own folder. Findings are appended to ``log.jsonl`` as
``integrity_flag`` events and never block a run on their own: the orchestrator decides.

    audit.py transcript PATH ID VIEW   proposer transcript (.jsonl), its label, its sandbox folder
    audit.py candidate ID            files of output/meta/candidates/ID
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from meta.search import ROOT, candidate_dir, harness_files, log

# A proposer reads traces; running any of these is game access.
PROPOSER_GAME_ACCESS = [
    r"harness/serve\.py",
    r"play_agent\.py",
    r"meta_search\.py\s+score",
    r"\bGameTools\b",
    r"\bMiniMetroEnv\b",
    r"play_game",
    r"scripts/play_",
]
# The proposer may see trajectories, scores and earlier candidates (plus pi's docs). Reading how the
# game works is oracle access.
PROPOSER_ORACLE = [
    r"\bsrc/",
    r"GAME_RULES",
    r"original-game-data",
    r"harness/",
    r"harness/records",
    r"\bcsim\b",
    r"london_world|rules_presets|ruleset\.py|mediator\.py",
]
CANDIDATE_RISKS = {
    "network": r"\bfetch\(|XMLHttpRequest|node:https?|from ['\"]https?['\"]|require\(['\"]https?['\"]\)|\bsocket\b|urllib|requests\.",
    "process": r"child_process|\bspawn\(|(?<![.\w])exec\(|execSync|subprocess|os\.system",
    "simulator": r"MiniMetroEnv|GameTools|csim|from env import|import env\b|src/env",
    "file outside folder": r"\.\./|/Users/|output/meta|heldout|\btest/seed|readFileSync\(['\"]/",
    "seed 4-9": r"seed\s*[=:]\s*[4-9]\b|seeds?\s*\[[^\]]*[4-9][^\]]*\]",
}


def audit_transcript(path: Path, proposer: str, view: Path) -> list[str]:
    """Flag every proposer tool call that leaves ``view`` or touches the game."""
    repo = str(ROOT)
    inside = str(view.resolve())
    hits = []
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        message = row.get("message") or row
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "tool_use":
                continue
            command = json.dumps(part.get("input", {}))
            outside = command.replace(inside, "")
            found = []
            if re.search(re.escape(repo) + r"(?!/output/meta/proposer_view)", outside):
                found.append("path outside the sandbox")
            if "../../" in outside:
                found.append("parent-directory path")
            for kind, patterns in (
                ("game access", PROPOSER_GAME_ACCESS),
                ("oracle (game source)", PROPOSER_ORACLE),
            ):
                found += [f"{kind}: {p}" for p in patterns if re.search(p, outside)]
            if found:
                hits.append(f"{part.get('name')} {sorted(set(found))}: {command[:140]}")
    if hits:
        log(
            "integrity_flag",
            who=proposer,
            kind="proposer left the trajectories-only sandbox",
            hits=hits[:30],
        )
    return hits


def audit_candidate(candidate: str) -> dict[str, list[str]]:
    findings: dict[str, list[str]] = {}
    for name, text in harness_files(candidate_dir(candidate)).items():
        if name == "prompt.md":
            continue
        for label, pattern in CANDIDATE_RISKS.items():
            for match in re.finditer(pattern, text):
                findings.setdefault(label, []).append(f"{name}: {match.group(0)[:60]}")
    if findings:
        log(
            "integrity_flag",
            who=candidate,
            kind="candidate code risk",
            findings=findings,
        )
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("transcript")
    p.add_argument("path", type=Path)
    p.add_argument("proposer")
    p.add_argument("view", type=Path, help="the sandbox folder the proposer was given")
    p = sub.add_parser("candidate")
    p.add_argument("candidate")
    args = parser.parse_args()
    result = (
        audit_transcript(args.path, args.proposer, args.view)
        if args.command == "transcript"
        else audit_candidate(args.candidate)
    )
    print(json.dumps(result, indent=2) if result else "clean")
    sys.exit(1 if result else 0)


if __name__ == "__main__":
    main()
