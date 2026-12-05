"""The tunnel-budget readouts a game host (the Mediator) carries."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from crossings import path_crossings, routed_corners, water_obstacles
from geometry.point import Point
from maps import MapDefinition
from ruleset import Ruleset


@lru_cache(maxsize=8192)
def _crossing_count(
    points: tuple[tuple[float, float], ...],
    is_looped: bool,
    rivers: tuple,
    line_geometry: str,
    corners: tuple | None,
) -> int:
    """``len(path_crossings(...))`` memoised on its plain inputs.

    ``path_crossings`` is pure in the station coordinates, loop flag, water, line
    shape and routed corners, so the count is a function of exactly this key. The
    observation reads ``consumed_tunnels`` several times per step while lines change
    only a few hundred times per game, so this skips nearly all of the geometry.
    """

    return len(
        path_crossings(
            [Point(x, y) for x, y in points],
            is_looped,
            rivers,
            line_geometry,
            None if corners is None else list(corners),
        )
    )


def _path_crossing_count(path: Any, rivers: tuple) -> int:
    corners = routed_corners(path)
    key_corners = (
        None
        if corners is None
        else tuple(None if c is None else tuple(c) for c in corners)
    )
    try:
        return _crossing_count(
            tuple((s.position.left, s.position.top) for s in path.stations),
            bool(path.is_looped),
            rivers,
            path.line_geometry,
            key_corners,
        )
    except TypeError:  # an unhashable input: compute directly
        return len(
            path_crossings(
                [station.position for station in path.stations],
                path.is_looped,
                rivers,
                path.line_geometry,
                corners,
            )
        )


class TunnelBudgetHost:
    """Mixin: the river-crossing budget, what lines use of it, and what is left.

    Split out of ``mediator.py`` (size budget); behaviour unchanged. Needs the host's
    ``map_definition``, ``ruleset``, ``paths`` and ``tunnel_bonus``.
    """

    map_definition: MapDefinition
    ruleset: Ruleset
    paths: list[Any]

    @property
    def num_tunnels(self) -> int | None:
        """The map's river-crossing budget (GM-09c) plus any persisted `tunnel_bonus`
        from a TUNNEL weekly upgrade (GM-10h); None = unbounded (CLASSIC).

        DERIVED live from `map_definition` — not a cached field — so it always
        agrees with `consumed_tunnels` (which reads the map's water) even if
        the map is swapped; a stale cached copy would fail open (review Codex). On an
        unbounded map the bonus is IGNORED (stays None); a nonzero bonus there is
        unreachable and rejected at save/load (GM-10h). A ruleset may replace the map's
        starting budget (``mm-current-2``: 3 tunnels on every map with water)."""

        budget = self.ruleset.tunnels_for_map(self.map_definition.tunnel_budget)
        if budget is None:
            return None
        return budget + getattr(self, "tunnel_bonus", 0)

    @property
    def consumed_tunnels(self) -> int:
        """Total river crossings across all COMMITTED lines (GM-09c).

        DERIVED from live-path centerlines (like available_locomotives), so it
        owns no stored state and every route-edit rollback restores it for free.
        An in-creation draft (is_being_created) is excluded so the count is clean
        mid-gesture; the creation gate adds the finishing path's own crossings.
        """

        rivers = water_obstacles(self.map_definition)
        if not rivers:
            return 0
        return sum(
            _path_crossing_count(path, rivers)
            for path in self.paths
            if not getattr(path, "is_being_created", False)
        )

    @property
    def available_tunnels(self) -> int | None:
        """Remaining tunnel budget, or None when the map is unbounded (CLASSIC)."""

        if self.num_tunnels is None:
            return None
        return max(0, self.num_tunnels - self.consumed_tunnels)
