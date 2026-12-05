"""The source digest a training run records and rechecks while it runs."""

from __future__ import annotations

import hashlib
from pathlib import Path


def runtime_digest(root: Path) -> str:
    """SHA-256 over the game and agent sources and the requirement files.

    The C simulator sources and build recipe count, while its build outputs do not.
    Kernel sources (``src/**/*.pyx``) count; their built modules do not, since
    each kernel returns exactly what the Python code it shadows returns.
    """

    paths = sorted(
        [
            *(root / "src").rglob("*.py"),
            *(root / "src").rglob("*.pyx"),
            *(root / "data" / "cities").glob("*.json"),
            *(root / "agent").rglob("*.py"),
            *(root / "csim").glob("*.py"),
            *(root / "csim" / "src").glob("*.c"),
            *(root / "csim" / "src").glob("*.h"),
            *(root / "csim" / "include").glob("*.h"),
            *[p for p in [(root / "csim" / "Makefile")] if p.is_file()],
            *root.glob("requirements*.txt"),
        ]
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(
            str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0"
        )
    return digest.hexdigest()
