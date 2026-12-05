"""Expose one recorded Mini Metro game to any MCP stdio client."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.mcp_server import serve  # noqa: E402
from harness.tools import GameTools  # noqa: E402
from rules_presets import RULES_PRESETS, VLM_RULES_PRESET  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-calls", type=int, default=1000)
    parser.add_argument(
        "--rules-preset", choices=list(RULES_PRESETS), default=VLM_RULES_PRESET
    )
    parser.add_argument("--map")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="answer observe(image=true) in text, for model APIs that reject tool-result images",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the game already recorded in --run-dir (replays its record first)",
    )
    parser.add_argument("--bc-checkpoint", type=Path, help="BC policy that plays the opening (expert takeover)")
    parser.add_argument("--takeover-ms", type=int, default=0, help="game time the BC policy plays before the agent")
    args = parser.parse_args()
    game = GameTools(
        args.run_dir,
        seed=args.seed,
        max_calls=args.max_calls,
        rules_preset=args.rules_preset,
        map_id=args.map,
        save_frames=args.save_frames,
        images=not args.no_images,
        resume=args.resume,
        bc_checkpoint=args.bc_checkpoint,
        takeover_ms=args.takeover_ms,
    )

    def stop(signum: int, frame: object) -> None:
        if game.busy:
            game.stop_requested = True
            return
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    serve(game, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
