"""Strip the save-v5/v6 additions so a fresh save can stand in for an older version."""

from __future__ import annotations

from typing import Any


def strip_v6_additions(document: dict[str, Any]) -> dict[str, Any]:
    """Return the document without the v6 Interchange inventory and station flags."""

    document.pop("interchangeInventory", None)
    for station in document["stations"]:
        station.pop("isInterchange", None)
    return document


def strip_v5_additions(document: dict[str, Any]) -> dict[str, Any]:
    """Return the document as v1-v4: legacy rules, no overcrowding timers, no v6 keys."""

    strip_v6_additions(document)
    document["rulesVersion"] = "rules-v1"
    for station in document["stations"]:
        station.pop("overcrowdingMs", None)
    return document
