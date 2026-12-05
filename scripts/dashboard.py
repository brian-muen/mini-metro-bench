"""Serve a live local dashboard of agent games (scripts/play_agent.py and meta-search runs).

Example:
    python scripts/dashboard.py   # then open http://127.0.0.1:8770
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _path in (SRC_ROOT, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from meta.dashboard import serve  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "output" / "meta" / "results",
        help="results folder: <variant>@<provider>-<model>-<effort>/<split>/seed<N> (default: %(default)s)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args(argv)
    server = serve(args.results_dir, args.host, args.port)
    print(
        f"Dashboard on http://{args.host}:{server.server_port} (results: {args.results_dir})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
