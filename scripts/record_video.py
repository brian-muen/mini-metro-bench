"""Render a recorded game as an animated GIF (or a smooth MP4) by replaying its record.

Every v9 record (``record.json``, written by the VLM, native-agent and pi players) holds one
call per 16 ms game tick, so the replay is exact. Each tick is bracketed for the renderer's
interpolator, and every video frame is drawn at its own point inside a tick, so trains glide
at any frame rate and speed (120 fps, or slow motion, are real frames, not repeats). Time
frozen on a weekly offer is skipped.

Example:
    python scripts/record_video.py output/meta/results/r3-b-brief13@sonnet/heldout/seed4
    python scripts/record_video.py RUN --start 300 --end 420 --speed 2
    python scripts/record_video.py RUN --format mp4 --fps 120 --size 2560x1440

GIF (the default) plays at 32x game speed, 20 fps, 960x540; MP4 at 4x, 60 fps, 1920x1080.
Needs ffmpeg on PATH (``brew install ffmpeg``). Writes ``<run>/video-<speed>x-<fps>fps.<gif|mp4>``
unless ``--out`` names another path.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Callable

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pygame  # noqa: E402

from config import screen_height, screen_width  # noqa: E402
from harness.frame import (  # noqa: E402
    _draw_station_labels,
    draw_play_view,
    play_renderer,
)
from harness.records.record import load_record  # noqa: E402
from harness.records.replay import build_replay_env  # noqa: E402
from maps import resolve_map  # noqa: E402

FrameSink = Callable[[bytes], None]


def render_video_frames(
    record_path: Path,
    sink: FrameSink,
    *,
    speed: float = 4.0,
    fps: int = 60,
    size: tuple[int, int] = (1920, 1080),
    labels: bool = False,
    start_s: float = 0.0,
    end_s: float | None = None,
    hold_s: float = 2.0,
) -> dict:
    """Replay ``record_path`` and hand ``sink`` one raw RGB frame (``size``) per video frame.

    A frame is due every ``speed / fps`` seconds of game time between ``start_s`` and
    ``end_s`` (default: the end of the game); the last frame is held for ``hold_s``.
    Returns the frame count and the replayed game's final time and deliveries.
    """

    if speed <= 0 or fps <= 0:
        raise ValueError(
            f"speed got {speed!r} and fps got {fps!r}; both must be positive "
            "(speed is game seconds per video second, e.g. 4; fps e.g. 60)"
        )
    if end_s is not None and end_s <= start_s:
        raise ValueError(
            f"end_s got {end_s!r}, not after start_s {start_s!r}; omit --end to run to game over"
        )
    record = load_record(record_path)
    env = build_replay_env(record)
    env.reset(
        seed=record.seed,
        map_definition=resolve_map(record.map_id, record.map_definition_version),
    )
    mediator = env.mediator
    pygame.init()
    renderer = play_renderer()
    canvas = pygame.Surface((screen_width, screen_height))
    step_ms = speed * 1000 / fps
    end_ms = None if end_s is None else end_s * 1000 + 1e-6
    # Frame k is due at start + k * step; computed per frame so float sums never drift.
    index, frames, last = 0, 0, None

    def due() -> float:
        return start_s * 1000 + index * step_ms - 1e-6

    def emit(alpha: float) -> None:
        nonlocal frames, last
        draw_play_view(canvas, mediator, renderer, alpha)
        if labels:
            _draw_station_labels(canvas, mediator)
        scaled = (
            canvas
            if size == (screen_width, screen_height)
            else pygame.transform.smoothscale(canvas, size)
        )
        last = pygame.image.tobytes(scaled, "RGB")
        sink(last)
        frames += 1

    if start_s <= 0:
        emit(1.0)
        index += 1
    for call in record.calls:
        before = mediator.time_ms
        renderer.before_step(mediator)
        env.step(deepcopy(call.action), dt_ms=call.dt_ms)
        renderer.after_step(mediator)
        after = mediator.time_ms
        if after <= before:  # an action, or time frozen on a weekly offer
            continue
        while due() <= after and (end_ms is None or due() <= end_ms):
            emit(min(1.0, max(0.0, (due() - before) / (after - before))))
            index += 1
        if end_ms is not None and due() > end_ms:
            break
    if last is None:
        raise ValueError(
            f"no frame fell between {start_s} s and {end_s} s; the game lasted "
            f"{mediator.time_ms / 1000:.1f} s of game time, so choose a window inside it"
        )
    for _ in range(round(hold_s * fps)):
        sink(last)
        frames += 1
    return {
        "frames": frames,
        "game_time_s": round(mediator.time_ms / 1000, 2),
        "deliveries": int(mediator.deliveries),
    }


def ffmpeg_sink(
    out: Path, size: tuple[int, int], fps: int
) -> tuple[FrameSink, Callable[[], None]]:
    """A sink piping raw frames into ffmpeg (H.264, yuv420p), and the function that finishes the file."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError(
            "ffmpeg is not on PATH; install it (macOS: brew install ffmpeg) to write MP4 video"
        )
    process = subprocess.Popen(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip

    def finish() -> None:
        process.stdin.close()
        if process.wait():
            raise RuntimeError(
                f"ffmpeg exited with code {process.returncode} writing {out}; its message is above"
            )

    return process.stdin.write, finish


def mp4_to_gif(mp4: Path, out: Path, fps: int) -> None:
    """Encode ``mp4`` as a looping GIF with a palette made from the whole clip (two streaming passes)."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError(
            "ffmpeg is not on PATH; install it (macOS: brew install ffmpeg) to write a GIF"
        )
    palette = mp4.with_name("palette.png")
    for command in (
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4),
         "-vf", f"fps={fps},palettegen=stats_mode=diff", str(palette)],
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(palette),
         "-lavfi", f"fps={fps}[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
         "-loop", "0", str(out)],
    ):  # fmt: skip
        if subprocess.run(command).returncode:
            raise RuntimeError(
                f"ffmpeg failed turning {mp4} into {out}; its message is above"
            )


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"size got {text!r}; use WIDTHxHEIGHT with even numbers, e.g. 1920x1080"
        ) from None
    if (
        width <= 0 or height <= 0 or width % 2 or height % 2
    ):  # H.264, also the GIF's source
        raise argparse.ArgumentTypeError(
            f"size got {text!r}; H.264 needs positive even dimensions, e.g. 1920x1080"
        )
    return width, height


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run", type=Path, help="run folder holding record.json, or the record itself"
    )
    parser.add_argument(
        "--format", choices=["gif", "mp4"], default="gif", help="(default: %(default)s)"
    )
    parser.add_argument(
        "--speed",
        type=float,
        help="game seconds per video second (default: GIF 32, MP4 4)",
    )
    parser.add_argument(
        "--fps", type=int, help="frames per second (default: GIF 20, MP4 60)"
    )
    parser.add_argument(
        "--size", type=_size, help="WIDTHxHEIGHT (default: GIF 960x540, MP4 1920x1080)"
    )
    parser.add_argument(
        "--start", type=float, default=0.0, help="game second to start at"
    )
    parser.add_argument(
        "--end", type=float, help="game second to stop at (default: game over)"
    )
    parser.add_argument(
        "--labels",
        action="store_true",
        help="tag stations S0, S1, ... as the agent saw them",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    record = args.run / "record.json" if args.run.is_dir() else args.run
    if not record.is_file():
        parser.error(
            f"{record} does not exist; pass a run folder holding record.json, or the record file"
        )
    gif = args.format == "gif"
    # Only an omitted setting takes the format's default; --speed 0 is refused below.
    args.speed = (32.0 if gif else 4.0) if args.speed is None else args.speed
    args.fps = (20 if gif else 60) if args.fps is None else args.fps
    args.size = (
        ((960, 540) if gif else (1920, 1080)) if args.size is None else args.size
    )
    if args.speed <= 0 or args.fps <= 0:
        parser.error(
            f"--speed {args.speed:g} and --fps {args.fps} must both be positive "
            "(speed is game seconds per video second, e.g. 8; fps e.g. 20)"
        )
    if gif and args.fps > 50:
        parser.error(
            f"--fps {args.fps} is too fast for a GIF: frame delays are whole hundredths of a "
            "second and browsers slow anything under 2 of them; use 50 or less, or --format mp4"
        )
    out = (
        args.out or record.parent / f"video-{args.speed:g}x-{args.fps}fps.{args.format}"
    )
    with tempfile.TemporaryDirectory() as scratch:
        mp4 = Path(scratch) / "clip.mp4" if gif else out
        sink, finish = ffmpeg_sink(mp4, args.size, args.fps)
        try:
            info = render_video_frames(
                record, sink, speed=args.speed, fps=args.fps, size=args.size,
                labels=args.labels, start_s=args.start, end_s=args.end,
            )  # fmt: skip
        finally:
            finish()
        if gif:
            mp4_to_gif(mp4, out, args.fps)
    seconds = info["frames"] / args.fps
    print(
        f"{out}: {info['frames']} frames, {seconds:.1f} s of video at {args.fps} fps "
        f"({args.speed:g}x); game ended at {info['game_time_s']} s with {info['deliveries']} delivered"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
