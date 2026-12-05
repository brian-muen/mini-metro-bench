"""Post-mortem of a finished game: how it ended, read from the game server's ``tools.jsonl``.

Every agent loop (pi, Claude Code) writes the same tool log, so one reading covers all runs. The report
names the station that ended the game (the highest overcrowding timer at game over), the lines through it,
how long it was in crisis, the network at the end, what was done in the final minute, and one category:

- ``unconnected station``: the killer was on no line.
- ``long single line``: on one line of 11 or more stations.
- ``network collapse``: 8 or more stations had their timers running at game over.
- ``single line``: on one shorter line.
- ``under-served transfer``: on two or more lines, and still overcrowded.

``flags`` add the structural faults present at the end (unused line slot, no loops, no tunnels, idle stock).

    python meta/postmortem.py                 write postmortem.json for every finished run and print a summary
    python meta/postmortem.py --run RUN_DIR   print one run's post-mortem
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

LONG_LINE = 11
COLLAPSE_TIMERS = 8
FINAL_S = 60

_STATION = re.compile(
    r"^S(\d+) (INTERCHANGE )?(\w+) at \((-?\d+), (-?\d+)\); waiting: (.*?)(?:; overcrowding timer ([\d.]+) of [\d.]+ s)?$",
    re.M,
)
_LINE = re.compile(
    r"^L(\d+): stations \[([\d,\s]*)\]( loop)?; trains (\d+), carriages (\d+)(.*)$",
    re.M,
)
_HEADING = re.compile(
    r"train \d+ (?:running[^,]*, \d+ riders, on hop [^,]*, heading to S(\d+)|stopped at S\d+[^,]*, \d+ riders, next S(\d+))"
)


def _number(pattern: str, text: str, default: float = 0) -> float:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else default


def parse_state(text: str) -> dict[str, Any]:
    """The parts of ``describe_state`` text a post-mortem needs."""

    stations = {}
    for m in _STATION.finditer(text):
        wants = {
            shape: int(count)
            for shape, count in re.findall(
                r"(\w+) x(\d+)", m[6] if m[6] != "none" else ""
            )
        }
        stations[int(m[1])] = {
            "id": int(m[1]),
            "shape": m[3],
            "interchange": bool(m[2]),
            "x": int(m[4]),
            "y": int(m[5]),
            "waiting": sum(wants.values()),
            "wants": wants,
            "timer": float(m[7] or 0),
        }
    lines = [
        {
            "id": int(m[1]),
            "stations": [int(s) for s in m[2].split(",") if s.strip()],
            "loop": bool(m[3]),
            "trains": int(m[4]),
            "carriages": int(m[5]),
            "heading": [int(a or b) for a, b in _HEADING.findall(m[6])],
        }
        for m in _LINE.finditer(text)
    ]
    used = re.search(r"lines in use: (\d+) of (\d+) unlocked", text)
    return {
        "time_s": _number(r"Game time ([\d.]+) s", text),
        "delivered": int(_number(r"Delivered (\d+)", text)),
        "stations": stations,
        "lines": lines,
        "lines_used": int(used[1]) if used else len(lines),
        "lines_unlocked": int(used[2]) if used else len(lines),
        "locos": int(_number(r"locomotives available: (\d+)", text)),
        "carriages": int(_number(r"carriages available: (\d+)", text)),
        "tunnels": int(_number(r"tunnels available: (\d+)", text)),
    }


def categorize(killer: dict[str, Any], *, timers_running: int) -> str:
    lines = killer["lines"]
    if not lines:
        return "unconnected station"
    if len(lines) == 1 and lines[0]["length"] >= LONG_LINE:
        return "long single line"
    if timers_running >= COLLAPSE_TIMERS:
        return "network collapse"
    return "single line" if len(lines) == 1 else "under-served transfer"


def _rows(run: Path) -> list[dict[str, Any]]:
    with (run / "tools.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def postmortem(run: Path) -> dict[str, Any]:
    """How the game in ``run`` ended, or why there is nothing to diagnose."""

    run = Path(run)
    result = (
        json.loads((run / "result.json").read_text())
        if (run / "result.json").exists()
        else {}
    )
    rows = _rows(run) if (run / "tools.jsonl").exists() else []
    if not rows or not rows[-1].get("game_over") or result.get("aborted"):
        why = (
            f"aborted: {result['aborted']}"
            if result.get("aborted")
            else "no game over in its tool log"
        )
        return {"ended": False, "why": f"the game did not reach game over ({why})"}
    states = [(row, parse_state(row.get("state_text") or "")) for row in rows]
    end = states[-1][1]
    end_s = rows[-1]["sim_time_ms"] / 1000
    stations = end["stations"]
    k = max(stations.values(), key=lambda s: (s["timer"], s["waiting"]))
    through = [line for line in end["lines"] if k["id"] in line["stations"]]
    calm_s = 0.0  # last time the killer's timer was not running
    for row, st in states:
        if st["stations"].get(k["id"], {}).get("timer", 0) == 0:
            calm_s = row["sim_time_ms"] / 1000
    timers = sum(1 for s in stations.values() if s["timer"] > 0)
    on_a_line = {s for line in end["lines"] for s in line["stations"]}
    killer = {
        "id": k["id"],
        "shape": k["shape"],
        "interchange": k["interchange"],
        "waiting": k["waiting"],
        "wants": k["wants"],
        "lines": [
            {
                "line": line["id"],
                "length": len(line["stations"]),
                "trains": line["trains"],
                "loop": line["loop"],
            }
            for line in through
        ],
        "trains_heading_to_it": sum(line["heading"].count(k["id"]) for line in through),
        "crisis_s": round(end_s - calm_s, 1),
    }
    lengths = [len(line["stations"]) for line in end["lines"]] or [0]
    flags = [
        name
        for name, present in (
            ("unused line slot", end["lines_unlocked"] > len(end["lines"])),
            ("no loops", not any(line["loop"] for line in end["lines"])),
            ("no tunnels left", end["tunnels"] == 0),
            ("idle stock", end["locos"] > 0 or end["carriages"] > 0),
            ("stations on no line", len(stations) > len(on_a_line & set(stations))),
        )
        if present
    ]
    final = [row for row in rows if row["sim_time_ms"] / 1000 >= end_s - FINAL_S]
    acts = [row for row in final if row["name"] == "act"]
    own = Counter(
        a.get("type")
        for row in acts
        if not str(row["arguments"].get("plan", "")).startswith("autopilot")
        for a in row["arguments"].get("actions", [])
    )
    return {
        "ended": True,
        "deliveries": rows[-1].get("deliveries"),
        "sim_time_s": round(end_s, 1),
        "category": categorize(killer, timers_running=timers),
        "flags": flags,
        "killer": killer,
        "network": {
            "stations": len(stations),
            "lines": len(end["lines"]),
            "lines_unlocked": end["lines_unlocked"],
            "longest_line": max(lengths),
            "mean_line": round(sum(lengths) / len(lengths), 1),
            "loops": sum(line["loop"] for line in end["lines"]),
            "unconnected": len(stations) - len(on_a_line & set(stations)),
            "timers_running": timers,
            "tunnels": end["tunnels"],
            "idle_locos": end["locos"],
            "idle_carriages": end["carriages"],
        },
        "final_minute": {
            "calls": len(final),
            "player_actions": dict(own),
            "autopilot_actions": sum(
                len(row["arguments"].get("actions", []))
                for row in acts
                if str(row["arguments"].get("plan", "")).startswith("autopilot")
            ),
            "rejected": sum(
                row.get("state_text", "").count("\nREJECTED:") for row in acts
            ),
        },
    }


def write_postmortem(run: Path) -> dict[str, Any]:
    report = postmortem(run)
    (Path(run) / "postmortem.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def load_postmortem(run: Path) -> dict[str, Any]:
    """The saved post-mortem, written first if the run finished after the last one was taken."""

    path = Path(run) / "postmortem.json"
    result = Path(run) / "result.json"
    if path.exists() and (
        not result.exists() or path.stat().st_mtime >= result.stat().st_mtime
    ):
        return json.loads(path.read_text())
    return write_postmortem(run)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]
    from meta.dashboard_data import run_dirs

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results", type=Path, default=root / "output" / "meta" / "results"
    )
    parser.add_argument("--run", type=Path, help="print one run's post-mortem instead")
    args = parser.parse_args()
    if args.run:
        print(json.dumps(postmortem(args.run), indent=2))
        return
    counts: Counter = Counter()
    for run in run_dirs(args.results):
        if (run / "result.json").exists():
            report = load_postmortem(run)
            if report["ended"]:
                counts[report["category"]] += 1
    print(
        f"{sum(counts.values())} finished games: "
        + ", ".join(f"{n} {c}" for c, n in counts.most_common())
    )


if __name__ == "__main__":
    main()
