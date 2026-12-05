"""Guard the overcrowding settings that saves and agent records do not store."""

from __future__ import annotations

from typing import Any

from config import station_overcrowding_limit_ms, station_overcrowding_threshold

_CANONICAL = (
    ("station_overcrowding_threshold", station_overcrowding_threshold),
    ("station_overcrowding_limit_ms", station_overcrowding_limit_ms),
)


def require_canonical_overcrowding(mediator: Any, action: str) -> None:
    """Reject a game whose overcrowding settings would not survive ``action``.

    Saves and agent-play records store the game-over rule but not its threshold or
    limit, which reload from config (or from the game's ruleset, which a record names
    through its rules preset); a changed value would silently revert.
    """

    ruleset = getattr(mediator, "ruleset", None)
    ruleset_limit = getattr(ruleset, "overcrowding_limit_ms", None)
    for name, default in _CANONICAL:
        source = "the config default"
        if name == "station_overcrowding_limit_ms" and ruleset_limit is not None:
            default = ruleset_limit
            source = f"the {ruleset.name!r} rules' value"
        value = getattr(mediator, name, default)
        if value != default:
            raise ValueError(
                f"cannot {action}: {name} is {value} but only {source} {default} is "
                f"recorded; restore {name} = {default} first"
            )
