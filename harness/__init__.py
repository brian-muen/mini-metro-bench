"""Game tools for any agent CLI: the MCP server, its tools, state text, frames, records and providers.

The game in ``src/`` imports its modules by bare name (``from env import MiniMetroEnv``),
so importing this package puts ``src/`` on ``sys.path`` once.
"""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
