"""Game briefings for the tool-using agents (native agent and pi), kept apart from the VLM prompt.

A preset listed in ``AGENT_BRIEFINGS`` gets its own Markdown briefing, written for the
MCP ``act`` tool rather than the VLM's one-reply format. Any other preset, or a map
without a station schedule (the briefings describe London's), keeps the VLM briefing.
"""

from __future__ import annotations

from pathlib import Path

from harness.prompt import system_prompt

_DIRECTORY = Path(__file__).resolve().parent
AGENT_BRIEFINGS = {"mini-metro-env": "mini-metro-env.md"}


def agent_briefing(rules_preset: str, *, timed_stations: bool = True) -> str:
    """The briefing a tool-using agent gets for ``rules_preset``."""

    name = AGENT_BRIEFINGS.get(rules_preset)
    if name is None or not timed_stations:
        return system_prompt(rules_preset, timed_stations=timed_stations)
    return (_DIRECTORY / name).read_text(encoding="utf-8")
