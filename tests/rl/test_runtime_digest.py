"""The run source digest covers kernel sources and is unchanged without them."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from rl.runtime_digest import runtime_digest


def _old_digest(root):
    paths = sorted(
        [
            *(root / "src").rglob("*.py"),
            *(root / "agent").rglob("*.py"),
            *root.glob("requirements*.txt"),
        ]
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(
            str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0"
        )
    return digest.hexdigest()


class RuntimeDigestTest(unittest.TestCase):
    def test_kernel_sources_count_and_built_modules_do_not(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "src" / "accel").mkdir(parents=True)
            (root / "agent").mkdir()
            (root / "src" / "game.py").write_text("x = 1\n")
            (root / "agent" / "play.py").write_text("y = 2\n")
            (root / "requirements.txt").write_text("numpy\n")
            self.assertEqual(runtime_digest(root), _old_digest(root))

            (root / "src" / "accel" / "lane.pyx").write_text("def f(): pass\n")
            with_kernel = runtime_digest(root)
            self.assertNotEqual(with_kernel, _old_digest(root))
            (root / "src" / "accel" / "lane.pyx").write_text("def g(): pass\n")
            self.assertNotEqual(runtime_digest(root), with_kernel)

            edited = runtime_digest(root)
            (root / "src" / "accel" / "lane.cpython-313-darwin.so").write_bytes(b"\0")
            self.assertEqual(runtime_digest(root), edited)

    def test_c_simulator_sources_and_build_recipe_count_but_outputs_do_not(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "csim" / "src"
            source.mkdir(parents=True)
            before = runtime_digest(root)
            for relative in (
                "csim/src/graph.c",
                "csim/include/csim_graph.h",
                "csim/csim_graph.py",
                "csim/Makefile",
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("first")
                added = runtime_digest(root)
                self.assertNotEqual(before, added, relative)
                path.write_text("edited")
                edited = runtime_digest(root)
                self.assertNotEqual(added, edited, relative)
                before = edited
            (root / "csim" / "build").mkdir()
            (root / "csim" / "build" / "libcsim.so").write_bytes(b"binary")
            self.assertEqual(runtime_digest(root), before)

    def test_city_asset_changes_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            assets = root / "data" / "cities"
            assets.mkdir(parents=True)
            before = runtime_digest(root)
            city = assets / "london.json"
            city.write_text('{"grid": [1, 2]}')
            added = runtime_digest(root)
            self.assertNotEqual(before, added)
            city.write_text('{"grid": [1, 3]}')
            self.assertNotEqual(added, runtime_digest(root))

    def test_the_shipped_tree_digests_without_error(self):
        root = Path(__file__).resolve().parents[2]
        self.assertRegex(runtime_digest(root), "^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
