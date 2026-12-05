"""Local read-only dashboard for pi harness games (``meta/search.py`` results).

Serves ``dashboard.html`` with its stylesheet and script, and a JSON API over the run
folders that ``meta/dashboard_data.py`` reads:

- ``/api/runs``: every run, most recently active first.
- ``/api/groups``: per harness, model, thinking level and split, each seed's score and the mean.
- ``/api/runs/<name>/timeline``: the run, and its game calls and model steps tied together.
- ``/api/runs/<name>/calls/<N>``: the state text the game returned for call N.
- ``/api/runs/<name>/steps/<i>/tools/<j>``: the result the model got for that tool call.
- ``/frames/<name>/turn<NNNN>.png``: the picture saved after a game call.

``<name>`` is ``<variant>@<provider>-<model>-<effort>/<split>/seed<N>``, URL-encoded as one path segment.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from meta.dashboard_data import (
    FRAME_NAME,
    call_text,
    describe_run,
    group_runs,
    list_runs,
    load_timeline,
    plain,
    resolve_run,
    tool_text,
)

_HERE = Path(__file__).parent
_ASSETS = {
    "dashboard.css": "text/css; charset=utf-8",
    "dashboard.js": "text/javascript; charset=utf-8",
}


def render_page() -> bytes:
    return (_HERE / "dashboard.html").read_bytes()


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            # Frames never change once written; everything else is live.
            cache = "max-age=86400" if content_type == "image/png" else "no-store"
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _not_found(self, what: str) -> None:
            self._json({"error": f"not found: {what}"}, 404)

        def _run(self, name: str) -> Path | None:
            run_dir = resolve_run(root, name)
            if run_dir is None:
                self._not_found(
                    f"run {name!r}; runs are named <variant>@<provider>-<model>-<effort>/<split>/seed<N> under {root}"
                )
            return run_dir

        def do_GET(self) -> None:  # noqa: N802
            parts = [unquote(p) for p in urlparse(self.path).path.split("/") if p]
            if not parts:
                return self._send(200, render_page(), "text/html; charset=utf-8")
            if len(parts) == 1 and parts[0] in _ASSETS:
                return self._send(
                    200, (_HERE / parts[0]).read_bytes(), _ASSETS[parts[0]]
                )
            if parts == ["api", "runs"]:
                return self._json(list_runs(root))
            if parts == ["api", "groups"]:
                return self._json(group_runs(list_runs(root)))
            if len(parts) >= 4 and parts[:2] == ["api", "runs"]:
                return self._run_api(parts[2], parts[3:])
            if len(parts) == 3 and parts[0] == "frames":
                return self._frame(parts[1], parts[2])
            self._not_found(f"{self.path}; the page is at /")

        def _run_api(self, name: str, rest: list[str]) -> None:
            run_dir = self._run(name)
            if run_dir is None:
                return
            if rest == ["timeline"]:
                return self._json(
                    {"run": describe_run(run_dir), **load_timeline(run_dir)}
                )
            if len(rest) == 2 and rest[0] == "calls" and rest[1].isdigit():
                text = call_text(run_dir, int(rest[1]))
                if text is None:
                    return self._not_found(
                        f"call {rest[1]} in {name}; calls are numbered from 1"
                    )
                return self._json({"call": int(rest[1]), "state_text": text})
            if (
                len(rest) == 4
                and rest[0] == "steps"
                and rest[2] == "tools"
                and rest[1].isdigit()
                and rest[3].isdigit()
            ):
                text = tool_text(run_dir, int(rest[1]), int(rest[3]))
                if text is None:
                    return self._not_found(
                        f"step {rest[1]} tool {rest[3]} in {name}; both count from 0 as the timeline lists them"
                    )
                return self._json({"text": text})
            self._not_found(
                f"{'/'.join(rest)} for {name}; use timeline, calls/<N> or steps/<i>/tools/<j>"
            )

        def _frame(self, name: str, file: str) -> None:
            run_dir = self._run(name)
            if run_dir is None:
                return
            frame = run_dir / "frames" / file
            if not (
                FRAME_NAME.match(file)
                and plain(frame.parent)
                and plain(frame)
                and frame.is_file()
            ):
                return self._not_found(
                    f"frame {file!r} in {name}; frames are named turn<NNNN>.png"
                )
            self._send(200, frame.read_bytes(), "image/png")

    return Handler


def serve(root: Path, host: str = "127.0.0.1", port: int = 8770) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(root))
