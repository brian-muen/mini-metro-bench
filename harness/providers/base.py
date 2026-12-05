"""What a provider is: a coding-agent CLI that plays the game through the MCP game server.

The game, its tools and the run folder are the same for every provider. A provider only says how
to start its CLI with that server attached (``launch``) and how to read its event stream afterwards
(``read_events``). Each provider maps model keys to ids in ``MODELS``, using either
its built-in aliases or the user's configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

# The game's MCP tools. Variants may add tools on top (pi extensions); none are removed.
GAME_TOOLS = ("observe", "act", "advance", "finish")


@dataclass(frozen=True)
class Server:
    """How to start the game's MCP server: ``command args...`` run in ``cwd``."""

    command: str
    args: tuple[str, ...]
    cwd: str


@dataclass(frozen=True)
class Variant:
    """What a harness variant changes: the task prompt, and tools added by extensions."""

    id: str = "base"
    prompt: str | None = None  # None: the built-in task prompt (harness/run.py PROMPT)
    extensions: tuple[Path, ...] = ()  # pi extensions (*.ts) that register extra tools
    extra_tools: tuple[str, ...] = ()  # names of the tools those extensions register
    folder: Path | None = None  # the variant's folder, passed to its extensions


@dataclass(frozen=True)
class Launch:
    """One CLI invocation: argv, text written to its stdin (None closes it), and the environment
    variables to set and to remove on top of the caller's."""

    argv: list[str]
    stdin: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    unset_env: tuple[str, ...] = ()


class Provider(Protocol):
    name: str
    MODELS: dict[str, str]
    DEFAULT_MODEL: str
    DEFAULT_EFFORT: str
    EFFORTS: tuple[str, ...]
    RESUMES: bool  # True when a game cut off partway can be resumed (see harness.tools)

    def launch(
        self,
        *,
        model: str,
        effort: str,
        prompt: str,
        server: Server,
        variant: Variant,
        cwd: Path,
    ) -> Launch: ...

    def read_events(self, path: Path) -> dict:
        """Token usage, cost and the first provider error (``provider_error``) in ``path``."""
        ...
