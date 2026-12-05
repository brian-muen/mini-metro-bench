"""Turn a VLM run's saved frames into an animated GIF.

Example:
    python harness/gif.py output/vlm/my-run

Reads ``<run>/frames/turn*.png`` (written by ``play_vlm.py --save-frames``) and
writes ``<run>/<run name>.gif`` unless ``--out`` names another path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from PIL import Image
except ModuleNotFoundError as error:
    raise SystemExit(
        "GIF export requires Pillow; install it with python -m pip install pillow"
    ) from error


def build_gif(
    run_dir: Path,
    out: Path | None = None,
    *,
    width: int = 800,
    frame_ms: int = 120,
    hold_ms: int = 2500,
    colors: int = 128,
) -> Path:
    """Write the run's frames, in turn order, as a looping GIF that holds the
    final frame for ``hold_ms``. Returns the GIF's path."""

    frames_dir = run_dir / "frames"
    files = sorted(frames_dir.glob("turn*.png"))
    if not files:
        raise FileNotFoundError(
            f"{frames_dir} has no turn*.png frames; rerun scripts/play_agent.py (frames are "
            "saved unless --no-save-frames is passed)"
        )
    frames = []
    for path in files:
        with Image.open(path) as image:
            image = image.convert("RGB")
            height = round(image.height * width / image.width)
            frames.append(
                image.resize((width, height), Image.LANCZOS).quantize(colors=colors)
            )
    out = out if out is not None else run_dir / f"{run_dir.name}.gif"
    durations = [frame_ms] * (len(frames) - 1) + [hold_ms]
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="a run folder under output/vlm/")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--width", type=int, default=800, help="pixels (default 800)")
    parser.add_argument(
        "--frame-ms", type=int, default=120, help="per turn (default 120)"
    )
    parser.add_argument(
        "--hold-ms", type=int, default=2500, help="on the last frame (default 2500)"
    )
    args = parser.parse_args(argv)
    try:
        out = build_gif(
            args.run_dir,
            args.out,
            width=args.width,
            frame_ms=args.frame_ms,
            hold_ms=args.hold_ms,
        )
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
