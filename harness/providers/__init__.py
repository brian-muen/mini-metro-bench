"""Agent CLIs that can play the game. Add one by writing a class with ``launch`` and
``read_events`` (see ``base.Provider``) and listing it here."""

from __future__ import annotations

from harness.providers.antigravity import Antigravity
from harness.providers.base import Provider
from harness.providers.claude_code import ClaudeCode
from harness.providers.codex import Codex
from harness.providers.dsh import Dsh
from harness.providers.pi import Pi
from harness.providers.zcode import ZCode

PROVIDERS: dict[str, Provider] = {
    p.name: p for p in (Antigravity(), ClaudeCode(), Codex(), Dsh(), Pi(), ZCode())
}


def get_provider(name: str) -> Provider:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"provider {name!r} is not known; choose one of {sorted(PROVIDERS)}, "
            "or add a class to harness/providers/"
        ) from None
