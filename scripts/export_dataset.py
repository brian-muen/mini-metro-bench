"""Export verified VLM expert records as (state, action) decision samples for BC / DAgger.

Example:
    python scripts/export_dataset.py output/vlm-m6 --out output/dataset-m6

Each run directory (one holding record.json and summary.json) is replay-verified first;
a run that diverges, or whose summary says it aborted, is skipped and listed in
manifest.json with the reason. Exit status: 0 when every run exported, 1 when any was
skipped, 2 when nothing could be exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _path in (SRC_ROOT, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from harness.records.record import loads_record  # noqa: E402
from harness.records.replay import verify_record  # noqa: E402
from rl.dataset import (  # noqa: E402
    atomic_sample,
    write_atomic_samples,
    write_samples,
)
from rl.edit_dataset import turns_from_tools, write_edit_samples  # noqa: E402


def _json_lines(path: Path) -> list:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _export_run(
    run: Path,
    out: Path,
    *,
    atomic_actions: bool = False,
    edit_actions: bool = False,
    completed_only: bool = False,
    rules_preset: str | None = None,
) -> dict:
    entry: dict = {"run": run.name}
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary.get("termination") == "in_progress":
        return {
            **entry,
            "skipped": "human recording is still running; use Save and finish before exporting",
        }
    if summary.get("aborted"):
        return {**entry, "skipped": f"aborted: {summary['aborted']}"}
    settings_path = run / "run.json"
    settings = (
        json.loads(settings_path.read_text(encoding="utf-8"))
        if settings_path.exists()
        else {}
    )
    if settings.get("harness") == "native-agent" and "wall_seconds" not in summary:
        return {
            **entry,
            "skipped": "native agent is still running; export after its runtime finishes",
        }
    raw = (run / "record.json").read_bytes()
    record = loads_record(raw.decode("utf-8"))
    if rules_preset is not None and record.rules_preset != rules_preset:
        return {
            **entry,
            "skipped": f"rules preset {record.rules_preset!r} differs from requested {rules_preset!r}; export tasks separately",
        }
    if completed_only and not record.final_state.get("game_over"):
        return {
            **entry,
            "skipped": "capped or early-stopped record; --completed-only requires actual simulator game over",
        }
    for key in ("deliveries", "game_over"):
        if key in summary and summary[key] != record.final_state[key]:
            return {
                **entry,
                "skipped": f"summary {key}={summary[key]!r} disagrees with record {record.final_state[key]!r}; repair provenance before exporting",
            }
    samples = []

    def collect(index, call, before, after):
        samples.append(atomic_sample(index, call, before, after))

    result = verify_record(record, on_action=collect if atomic_actions else None)
    if not result.ok:
        return {**entry, "skipped": result.describe()}
    target = out / f"{run.name}.jsonl"
    seed_group = record.seed % 10
    split = "validation" if seed_group == 8 else "test" if seed_group == 9 else "train"
    digest = hashlib.sha256(raw).hexdigest()
    provenance = {
        "record_sha256": digest,
        "record_path": f"records/{run.name}/record.json",
        "split": split,
        "split_group": f"{record.rules_preset}/{record.map_id}@{record.map_definition_version}/seed{record.seed}",
        "expert": {
            key: settings.get(key)
            for key in ("backend", "model", "effort", "harness", "expert")
        },
        "termination": summary.get("termination"),
    }
    pending = target.with_suffix(".pending.jsonl")
    if edit_actions:
        turns, wait_source = None, None
        if (run / "turns.jsonl").exists():
            turns = [
                row
                for row in _json_lines(run / "turns.jsonl")
                if int(row["sim_time_ms"]) <= record.final_state["time_ms"]
            ]
            wait_source = "turns.jsonl"
        elif (run / "tools.jsonl").exists():
            turns = turns_from_tools(_json_lines(run / "tools.jsonl"))
            wait_source = "tools.jsonl"
        stats = write_edit_samples(
            record,
            str(pending),
            source=run.name,
            provenance=provenance,
            turns=turns,
            wait_source=wait_source,
        )
        count = stats["edit_samples"]
    elif atomic_actions:
        stats = write_atomic_samples(
            record,
            str(pending),
            source=run.name,
            provenance=provenance,
            samples=samples,
        )
        count = stats["samples"]
    else:
        count = write_samples(record, str(pending), source=run.name)
        stats = {"samples": count}
    if count == 0:
        pending.unlink()
        return {
            **entry,
            "skipped": "no accepted decision labels; collect an expert that takes valid actions",
        }
    destination = out / "records" / run.name
    destination.mkdir(parents=True)
    (destination / "record.json").write_bytes(raw)
    for name in ("summary.json", "run.json", "tools.jsonl", "turns.jsonl"):
        source_path = run / name
        if source_path.exists():
            (destination / name).write_bytes(source_path.read_bytes())
    pending.replace(target)
    return {
        **entry,
        "file": target.name,
        "samples": count,
        "rejected_actions": stats.get("rejected_actions"),
        **(
            {
                key: stats[key]
                for key in (
                    "converted_actions",
                    "excluded_actions",
                    "excluded_reasons",
                    "wait_samples",
                    "wait_turns_unmatched",
                )
            }
            if edit_actions
            else {}
        ),
        "provenance": provenance,
        "samples_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "verification": result.describe(),
        "verified": True,
        "seed": record.seed,
        "deliveries": summary.get("deliveries"),
        "game_over": summary.get("game_over"),
        "turns": summary.get("turns"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs_dir", type=Path, help="folder of play_vlm.py run folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--atomic-actions",
        action="store_true",
        help="write v2 pre-action graph states; omit rejected actions from BC targets",
    )
    parser.add_argument(
        "--edit-actions",
        action="store_true",
        help="write v3 single-step edit labels for the scored-edit policy; each "
        "action's edits are replay-checked (exact or network level) against the recorded action",
    )
    parser.add_argument(
        "--completed-only",
        action="store_true",
        help="export only actual game-over records",
    )
    parser.add_argument(
        "--rules-preset", help="reject records from any other task preset"
    )
    args = parser.parse_args(argv)
    if args.edit_actions and args.atomic_actions:
        parser.error(
            "--edit-actions and --atomic-actions write different schemas; pick one "
            "per corpus (v3 edit labels or v2 raw actions)"
        )
    runs = sorted(
        path.parent
        for path in args.runs_dir.glob("*/record.json")
        if (path.parent / "summary.json").exists()
    )
    if not runs:
        print(f"{args.runs_dir}: no finished runs (record.json + summary.json) found")
        return 2
    if args.out.exists():
        parser.error(
            f"--out {args.out} already exists; use a fresh directory so stale samples cannot enter this corpus"
        )
    args.out.mkdir(parents=True)
    entries = []
    for run in runs:
        try:
            entry = _export_run(
                run,
                args.out,
                atomic_actions=args.atomic_actions,
                edit_actions=args.edit_actions,
                completed_only=args.completed_only,
                rules_preset=args.rules_preset,
            )
        except (OSError, ValueError) as error:
            entry = {"run": run.name, "skipped": f"unreadable: {error}"}
        entries.append(entry)
        print(
            entry.get("skipped")
            and f"{run.name}: SKIPPED {entry['skipped']}"
            or f"{run.name}: {entry['samples']} samples"
        )
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "mini-metro-expert-corpus-v1",
                "collection": "expert_rollout",
                "atomic_actions": args.atomic_actions,
                "edit_actions": args.edit_actions,
                "completed_only": args.completed_only,
                "rules_preset": args.rules_preset,
                "split_rule": "seed modulo 10: 0-7 train, 8 validation, 9 test; keep every episode/prefix in its seed group",
                "runs": entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    exported = [e for e in entries if "file" in e]
    if not exported:
        return 2
    return 0 if len(exported) == len(entries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
