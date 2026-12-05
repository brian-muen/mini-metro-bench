"""Expert takeover games for DAgger: a BC policy plays the opening, then an agent CLI
(default Claude Code, Opus 5.5, high effort) takes over the same recorded game.

    pixi run -e dev python scripts/play_takeover.py output/edit-policy/bcx/x42-dag/ema.pt \
        --seeds 2000 2001 --takeover-min 5 10 --parallel 4 --out output/takeover/r1

One game per (seed, takeover minute) lands in OUT/s<seed>-t<min>/ with the usual run files
plus takeover.json (where the agent's own play begins). Finished games (result.json present)
are skipped, so rerunning only plays what is missing. Export with scripts/export_takeover.py,
which keeps only the agent's samples.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from harness.providers.base import Variant  # noqa: E402
from harness.run import PROMPT, play_game  # noqa: E402

TAKEOVER_PROMPT = PROMPT + """
You are TAKING OVER a game already in progress: another player built the current network
and played the first minutes. Do not restart. Begin with observe(image=true), assess the
existing lines, trains and any overcrowding, then improve and extend the network
(restructure, add lines, rebalance trains) as you judge best, and play on to the end.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--takeover-min", type=float, nargs="+", default=[5.0, 10.0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provider", default="claude-code")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-calls", type=int, default=2000)
    ap.add_argument("--timeout-s", type=float, default=6 * 3600)
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()
    # The game server plays the BC opening before it answers MCP, which can take minutes;
    # Claude Code's default MCP startup timeout would mark it failed.
    os.environ.setdefault("MCP_TIMEOUT", "1800000")
    for s in args.seeds:
        if s % 10 in (8, 9):
            ap.error(f"seed {s}: seeds ending in 8/9 export as validation/test, not training")
        if 1000 <= s <= 1127:
            ap.error(f"seed {s} is a benchmark seed")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t) for t in args.takeover_min for s in args.seeds]
    log = args.out / "takeover.log.jsonl"
    lock = threading.Lock()
    variant = Variant(id="takeover", prompt=TAKEOVER_PROMPT)

    def note(row):
        with lock:
            with log.open("a") as fh:
                fh.write(json.dumps({"time": time.strftime("%H:%M:%S"), **row}) + "\n")
            print(json.dumps(row), flush=True)

    def worker():
        while True:
            with lock:
                if not jobs:
                    return
                seed, minutes = jobs.pop(0)
            name = f"s{seed}-t{minutes:g}"
            folder = args.out / name
            if (folder / "result.json").exists():
                continue
            if folder.exists():  # an unfinished earlier attempt: never overwrite, keep aside
                folder.rename(args.out / f"{name}.failed-{int(time.time())}")
            note({"start": name})
            try:
                r = play_game(
                    folder, provider=args.provider, model=args.model, effort=args.effort,
                    variant=variant, seed=seed, max_calls=args.max_calls,
                    timeout_s=args.timeout_s, rules_preset="mini-metro-env",
                    save_frames=False, bc_checkpoint=args.checkpoint,
                    takeover_ms=round(minutes * 60_000),
                )
                note({"done": name, "deliveries": r.get("deliveries"), "takeover": r.get("takeover"),
                      "aborted": r.get("aborted"), "wall_s": r.get("wall_seconds"),
                      "calls": r.get("tool_calls")})
            except Exception as error:  # keep the other games going
                note({"error": name, "detail": repr(error)[:500]})

    threads = [threading.Thread(target=worker) for _ in range(args.parallel)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
