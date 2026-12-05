"""The checkpoint kernel copies plain JSON data exactly as the Python does."""

from __future__ import annotations

import builtins
import enum
import os
import random
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import recursive_checkpoint_schema as schema  # noqa: E402


class _Shape(enum.Enum):
    CIRCLE = "circle"


class _Name(str):
    pass


def _outcome(value):
    try:
        result = schema.safe_checkpoint_value(value)
    except Exception as error:  # noqa: BLE001 - the error is the outcome compared
        return ("raised", type(error), str(error))
    return ("returned", repr(result), _shape(result))


def _shape(value):
    """Types and identities a repr would not show."""

    kind = type(value)
    if kind is list:
        return [kind, [_shape(item) for item in value]]
    if kind is dict:
        return [kind, [(type(k), _shape(v)) for k, v in value.items()]]
    return kind


class _Generator:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def scalar(self):
        rng = self.rng
        roll = rng.random()
        if roll < 0.97:
            return rng.choice(
                [None, True, False, 0, -3, 2**70, "", "Station-x", 1.5, -0.0, 1e300]
            )
        return rng.choice(
            [
                float("nan"),
                float("inf"),
                np.float64(2.5),
                np.int64(3),
                _Shape.CIRCLE,
                _Name("s"),
                np.array([1, 2]),
                object(),
            ]
        )

    def value(self, depth: int = 0):
        rng = self.rng
        if depth > 5 or rng.random() < 0.4:
            return self.scalar()
        roll = rng.random()
        items = [self.value(depth + 1) for _ in range(rng.randint(0, 4))]
        if roll < 0.45:
            return items
        if roll < 0.55:
            return tuple(items)
        keys = [
            rng.choice(["a", "b", "c", "pathIds"])
            if rng.random() < 0.98
            else rng.choice([1, _Name("a"), None])
            for _ in items
        ]
        return dict(zip(keys, items))


@unittest.skipIf(schema._checkpoint_kernel is None, "checkpoint kernel not built")
class CheckpointKernelTest(unittest.TestCase):
    def _both(self, value):
        accelerated = _outcome(value)
        with mock.patch.object(schema, "_checkpoint_kernel", None):
            plain = _outcome(value)
        return accelerated, plain

    def test_random_documents_give_the_same_value_or_error(self):
        generator = _Generator(random.Random(11))
        copied = 0
        for _ in range(4000):
            value = generator.value()
            with self.subTest(value=value):
                accelerated, plain = self._both(value)
                self.assertEqual(accelerated, plain)
            copied += schema._checkpoint_kernel.coerce(value) is not None
        self.assertGreater(copied, 1500)

    def test_plain_items_are_the_same_objects(self):
        key, text, number = "k" * 3, "v" * 3, 2.5 * 3
        result = schema.safe_checkpoint_value([{key: [text, number]}])
        ((copied_key, inner),) = result[0].items()
        self.assertIs(copied_key, key)
        self.assertIs(inner[0], text)
        self.assertIs(inner[1], number)

    def test_deep_documents_match_the_python(self):
        for depth in (31, 32, 33, 80):
            value = 0
            for _ in range(depth):
                value = [value]
            with self.subTest(depth=depth):
                accelerated, plain = self._both(value)
                self.assertEqual(accelerated, plain)

    def test_replaced_globals_run_the_python(self):
        document = [1.5, [2.5]]
        with mock.patch.object(schema, "_PLAIN_TYPES", (bool, str)):
            accelerated, plain = self._both([1, [2]])
        self.assertEqual(accelerated, plain)
        self.assertEqual(plain[:2], ("raised", TypeError))
        checked = []

        def isfinite(number):
            checked.append(number)
            return True

        with mock.patch.object(schema, "_isfinite", isfinite):
            schema.safe_checkpoint_value(document)
        self.assertEqual(checked, [1.5, 2.5])
        calls = []
        shipped = schema.safe_checkpoint_value

        def spy(value):
            calls.append(value)
            return shipped(value)

        with mock.patch.object(schema, "safe_checkpoint_value", spy):
            shipped([[1], [2]])
        self.assertEqual(calls, [[1], [2]])

    def test_a_caller_near_the_recursion_limit_gets_the_same_outcome(self):
        document = 0
        for _ in range(25):
            document = [document]
        depth = len(_frames())
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(depth + 100)
        outcomes = set()
        try:
            for frames in range(0, 90, 3):
                with self.subTest(frames=frames):
                    accelerated = _nested(frames, lambda: _outcome(document))
                    with mock.patch.object(schema, "_checkpoint_kernel", None):
                        plain = _nested(frames, lambda: _outcome(document))
                    self.assertEqual(accelerated, plain)
                    outcomes.add(plain[0])
        finally:
            sys.setrecursionlimit(limit)
        self.assertEqual(outcomes, {"returned", "raised"})

    def test_shadowed_builtins_run_the_python(self):
        seen = []

        def recording_type(value):
            seen.append(value)
            return builtins.type(value)

        class Other:
            pass

        document = [{"a": [1.5, (2,)]}]
        shadows = [("type", recording_type)]
        shadows += [(name, Other) for name in ("list", "tuple", "dict", "float")]
        for name, shadow in shadows:
            for where in ("module", "builtins"):
                if where == "builtins" and name == "type":
                    continue
                with self.subTest(name=name, where=where):
                    owner = schema if where == "module" else builtins
                    with mock.patch.object(owner, name, shadow, create=True):
                        accelerated, plain = self._both(document)
                    self.assertEqual(accelerated, plain)
        self.assertTrue(seen)


def _frames():
    frame, frames = sys._getframe(), []
    while frame is not None:
        frames.append(frame)
        frame = frame.f_back
    return frames


def _nested(frames, call):
    return call() if frames == 0 else _nested(frames - 1, call)


if __name__ == "__main__":
    unittest.main()
