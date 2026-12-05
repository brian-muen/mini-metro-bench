"""Lazy import for the optional PyTorch training stack."""

from __future__ import annotations

import importlib
from functools import lru_cache
from types import SimpleNamespace
from typing import Any


@lru_cache(maxsize=1)
def require_rl_dependencies() -> SimpleNamespace:
    """Import PyTorch or raise one actionable error."""

    modules: dict[str, Any] = {}
    try:
        modules["torch"] = importlib.import_module("torch")
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is not installed; install requirements-rl-locked.txt before training"
        ) from error
    return SimpleNamespace(**modules)
