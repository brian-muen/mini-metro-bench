"""Meta-harness search commands; see meta/search.py."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]

from meta.search import main  # noqa: E402

if __name__ == "__main__":
    main()
