"""The save/leaderboard ``rulesVersion`` for each gameplay-rules combination.

Stdlib-only so the save schema, loader, writer and leaderboard all share one table.
A rules version names everything that changes how a game plays out but is not
otherwise stored in a save: the game-over rule and the line geometry.

* ``rules-v1``: per-passenger overdue rule, straight lines (every v1-v4 save).
* ``rules-v2``: station-overcrowding rule, straight lines.
* ``rules-v3``: station-overcrowding rule, octilinear lines (the current default).
* ``rules-v4``: per-passenger overdue rule, octilinear lines.
* ``rules-v5``: station-overcrowding rule, circular bends (``mm-current-8``).
* ``rules-v6``: per-passenger overdue rule, circular bends.
* ``rules-v7``/``rules-v8``: the two rules on circular bends and ranked leg order
  (``mm-current-10``). They name the rules in a state digest; a save never carries them
  (``save_game`` refuses that geometry).
"""

from __future__ import annotations

LEGACY_RULES_VERSION = "rules-v1"
OVERCROWDING_RULES_VERSION = "rules-v2"
OCTILINEAR_RULES_VERSION = "rules-v3"
OCTILINEAR_OVERDUE_RULES_VERSION = "rules-v4"
ORIGINAL_RULES_VERSION = "rules-v5"
ORIGINAL_OVERDUE_RULES_VERSION = "rules-v6"
ROUTED_RULES_VERSION = "rules-v7"
ROUTED_OVERDUE_RULES_VERSION = "rules-v8"

_RULES_VERSION_BY_RULES = {
    ("overdue_passengers", "straight"): LEGACY_RULES_VERSION,
    ("overcrowding", "straight"): OVERCROWDING_RULES_VERSION,
    ("overcrowding", "octilinear"): OCTILINEAR_RULES_VERSION,
    ("overdue_passengers", "octilinear"): OCTILINEAR_OVERDUE_RULES_VERSION,
    ("overcrowding", "original"): ORIGINAL_RULES_VERSION,
    ("overdue_passengers", "original"): ORIGINAL_OVERDUE_RULES_VERSION,
    ("overcrowding", "original-routed"): ROUTED_RULES_VERSION,
    ("overdue_passengers", "original-routed"): ROUTED_OVERDUE_RULES_VERSION,
}
GAME_OVER_RULE_BY_RULES_VERSION = {
    version: rule for (rule, _geometry), version in _RULES_VERSION_BY_RULES.items()
}
LINE_GEOMETRY_BY_RULES_VERSION = {
    version: geometry for (_rule, geometry), version in _RULES_VERSION_BY_RULES.items()
}


def rules_version_for(game_over_rule: str, line_geometry: str = "straight") -> str:
    """Name the rules version a game-over rule and line geometry are played under."""

    try:
        return _RULES_VERSION_BY_RULES[(game_over_rule, line_geometry)]
    except KeyError:
        known = ", ".join(
            f"({rule!r}, {geometry!r})" for rule, geometry in _RULES_VERSION_BY_RULES
        )
        raise ValueError(
            f"Unknown (game_over_rule, line_geometry) pair "
            f"({game_over_rule!r}, {line_geometry!r}); expected one of {known}."
        ) from None
