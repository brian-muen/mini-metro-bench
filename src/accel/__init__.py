"""Optional compiled kernels (Cython) for hot simulation paths.

Each kernel returns bit for bit what the Python code it shadows returns, or
None when an input is outside the range it computes exactly; the caller then
runs its Python code. Build them with ``python scripts/build_accel.py``. Set
``MINI_METRO_NO_ACCEL=1`` to ignore built kernels (the Python code then runs
everywhere, as it does when they are not built). ``MINI_METRO_REQUIRE_ACCEL=1``
makes a kernel that is not built an ImportError instead (CI sets it).
"""

from __future__ import annotations

import importlib
import os
from operator import is_
from types import ModuleType
from typing import Any, Callable, Iterable

ENABLED = os.environ.get("MINI_METRO_NO_ACCEL", "") in ("", "0")
REQUIRED = os.environ.get("MINI_METRO_REQUIRE_ACCEL", "") == "1"


def load(name: str) -> ModuleType | None:
    """The built kernel module ``accel.<name>``, or None (not built or disabled)."""

    if not ENABLED:
        return None
    try:
        return importlib.import_module(f"accel.{name}")
    except ImportError as error:
        if REQUIRED:
            raise ImportError(
                f"kernel accel.{name} is not built ({error}) but MINI_METRO_REQUIRE_ACCEL=1; "
                "run python scripts/build_accel.py, or unset it to fall back to Python"
            ) from error
        return None


station_equality: tuple[type, Callable[..., Any], Any] | None = None
"""``(Station, Station.__eq__, its code)`` as ``entity.station`` defined them,
which ``route_planner`` (importable without the entities) may compare by id."""


def register_station(station_type: type) -> None:
    """Record ``station_type``'s equality as shipped; ``entity.station`` calls it."""

    global station_equality
    shipped = station_type.__eq__
    station_equality = (station_type, shipped, shipped.__code__)


def _same_objects(current: Iterable[Any], saved: Iterable[Any]) -> bool:
    return all(map(is_, current, saved))


_ident = load("ident")
same_objects: Callable[[Iterable[Any], Iterable[Any]], bool] = (
    _same_objects if _ident is None else _ident.same_objects
)
"""``all(map(operator.is_, current, saved))``, the identity check of two sequences."""
id_hash_for: Callable[..., Callable[[Any], int]] | None = (
    None if _ident is None else _ident.id_hash_for
)
"""Makes the compiled ``hash(self.id)`` the entities install as ``__hash__`` (or None)."""


def is_plain_id_hash(function: Any) -> bool:
    """Whether ``function`` is a compiled entity hash whose ``hash`` is the builtin."""

    return _ident is not None and _ident.is_plain_id_hash(function)
