"""Minimal synchronous MCP stdio transport; no network listener or extra dependencies.

Protocol: https://modelcontextprotocol.io/specification/2025-06-18/basic/transports
Tools: https://modelcontextprotocol.io/specification/2025-06-18/server/tools
"""

from __future__ import annotations

import json
from typing import TextIO

from harness.briefing import agent_briefing
from harness.game import new_env
from harness.tools import TOOLS, GameTools

INSTRUCTIONS = """Play Mini Metro through observe, act, advance, finish. Game time is paused
between calls. act does not advance time. advance stops at new stations, weekly
offers, or game over. Choose pending weekly offers before advancing. Use observe
with image=true when a screenshot helps. Continue playing until STOP. A tool-budget
stop is a capped result, not a lifetime score. Keep your plan in this conversation.
The game rules below describe action JSON; use that JSON inside act, not as a final
answer. Finish with a short report only after the game ends or a budget is reached.
"""


def server_instructions(rules_preset: str, map_id: str | None, *, seed: int = 0) -> str:
    """The instructions this server sends at ``initialize`` for a game of ``rules_preset`` on
    ``map_id``, built without starting a recorded game. For a CLI that does not pass an MCP
    server's instructions to its model, so they can travel in the prompt instead."""

    env = new_env(seed, map_id, rules_preset=rules_preset)
    timed = env.mediator.map_definition.station_schedule is not None
    return INSTRUCTIONS + "\n" + agent_briefing(rules_preset, timed_stations=timed)


def serve(game: GameTools, source: TextIO, sink: TextIO) -> None:
    try:
        for line in source:
            request = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                    raise ValueError("Expected a JSON-RPC 2.0 request object")
                if "id" not in request:
                    continue
                method = request.get("method")
                params = request.get("params", {})
                if not isinstance(params, dict):
                    raise ValueError("Request params must be an object")
                if method == "initialize":
                    version = params.get("protocolVersion")
                    result = {
                        "protocolVersion": version
                        if version
                        in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
                        else "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mini-metro", "version": "1.0.0"},
                        "instructions": INSTRUCTIONS + "\n" + game.briefing,
                    }
                elif method == "ping":
                    result = {}
                elif method == "tools/list":
                    result = {"tools": TOOLS}
                elif method == "tools/call":
                    result = game.call(params.get("name"), params.get("arguments", {}))
                else:
                    sink.write(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": request["id"],
                                "error": {
                                    "code": -32601,
                                    "message": f"Unknown method {method!r}; use initialize, ping, tools/list, tools/call",
                                },
                            }
                        )
                        + "\n"
                    )
                    sink.flush()
                    continue
                response = {"jsonrpc": "2.0", "id": request["id"], "result": result}
            except (ValueError, TypeError) as error:
                response = {
                    "jsonrpc": "2.0",
                    "id": request.get("id") if isinstance(request, dict) else None,
                    "error": {
                        "code": -32602 if isinstance(request, dict) else -32700,
                        "message": f"Invalid MCP request: {error}; send newline-delimited JSON-RPC 2.0",
                    },
                }
            sink.write(json.dumps(response) + "\n")
            sink.flush()
            if game.stop_requested:
                break
    finally:
        game.close()
