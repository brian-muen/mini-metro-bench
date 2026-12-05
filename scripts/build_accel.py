"""Build the optional Cython kernels in ``src/accel`` in place.

Usage (repo root): python scripts/build_accel.py [--clean]

Generated C and object files go under ``output/accel-build/`` with repo-relative
paths (``c/src/accel/*.c``, ``tmp/...``); ``--clean`` removes them and the built
``.so`` files.

Needs Cython and a C compiler. ``-ffp-contract=off`` is required: a fused
multiply-add rounds once where Python rounds twice, so contracted code would
not be bit-identical to the Python it shadows.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCEL = ROOT / "src" / "accel"
BUILD = ROOT / "output" / "accel-build"
FLAGS = ["-O2", "-ffp-contract=off"]


def main() -> int:
    if sys.argv[1:] == ["--clean"]:
        for built in ACCEL.glob("*.so"):
            built.unlink()
            print("removed", built.relative_to(ROOT))
        if BUILD.exists():
            shutil.rmtree(BUILD)
            print("removed", BUILD.relative_to(ROOT))
        return 0
    from Cython.Build import cythonize
    from setuptools import Extension, setup

    # Relative paths: Cython and setuptools mirror a source's path under the build
    # directories, so an absolute one recreates the whole home folder there.
    os.chdir(ROOT)
    build = BUILD.relative_to(ROOT)
    sources = sorted(ACCEL.glob("*.pyx"))
    extensions = [
        Extension(
            f"accel.{source.stem}",
            [str(source.relative_to(ROOT))],
            extra_compile_args=FLAGS,
        )
        for source in sources
    ]
    sys.argv = [
        sys.argv[0],
        "build_ext",
        "--build-lib",
        "src",
        "--build-temp",
        str(build / "tmp"),
    ]
    setup(
        name="mini-metro-accel",
        ext_modules=cythonize(
            extensions,
            build_dir=str(build / "c"),
            compiler_directives={"language_level": 3},
            quiet=True,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
