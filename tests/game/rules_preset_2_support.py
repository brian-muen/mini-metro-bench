"""Shared helpers for the mm-current-2 test modules (not itself a test module)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from env import MiniMetroEnv

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FIXTURE = SCRIPTS / "fixtures" / "expert-record-v9-mm-current-2.json"
MM2 = "mm-current-2"


def make_env(preset: str = MM2, seed: int = 1, **options) -> MiniMetroEnv:
    env = MiniMetroEnv(rules_preset=preset, dt_ms=16, **options)
    env.reset(seed=seed)
    return env


def run_to_boundary(env: MiniMetroEnv, limit: int = 1300) -> None:
    for _ in range(limit):
        if env.mediator.is_week_boundary_pending:
            return
        env.step({"type": "noop"})
    raise AssertionError("no week boundary within the step limit")


def offer_kinds(env: MiniMetroEnv) -> list[str]:
    return [offer.kind.value for offer in env.mediator.current_offers]
