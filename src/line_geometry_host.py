"""The ``line_geometry`` switch a game host (the Mediator) carries."""

from __future__ import annotations

from entity.path import Path
from line_geometry import validate_geometry


class LineGeometryHost:
    """Mixin: which shape lines are drawn and driven in.

    ``"octilinear"`` is the 0/45/90 degree routing used by new games;
    ``"straight"`` is the earlier single-chord geometry that saves, agent-play
    records and recursive scenarios predating it replay on.  Set it right after
    construction or load, like ``game_over_rule``; lines created through
    ``path_lifecycle`` take the host's geometry.
    """

    _line_geometry: str
    paths: list[Path]

    @property
    def line_geometry(self) -> str:
        return self._line_geometry

    @line_geometry.setter
    def line_geometry(self, value: str) -> None:
        value = validate_geometry(value)
        if value == self._line_geometry:
            return
        self._line_geometry = value
        # Lines drawn so far take the new shape; trains keep their progress.
        for path in self.paths:
            path.line_geometry = value
            path.rebuild_geometry()
