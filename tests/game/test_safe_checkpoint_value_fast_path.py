"""``safe_checkpoint_value``'s fast paths return what its type checks returned.

The reference below is the function before the exact-type fast paths; every
save digest goes through the function, so outputs must match exactly,
including types (``True`` vs ``1``, ``1`` vs ``1.0``) and ``-0.0``.
"""

import enum
import math
import os
import sys
import unittest

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

from env import MiniMetroEnv
from recursive_checkpoint_schema import safe_checkpoint_value
from save_game import serialize_game


def reference(value):
    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isfinite(number):
            return number
        label = (
            "NaN" if math.isnan(number) else ("Infinity" if number > 0 else "-Infinity")
        )
        return {"$nonFinite": label}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, enum.Enum):
        return reference(value.value)
    if isinstance(value, np.ndarray):
        return reference(value.tolist())
    if isinstance(value, (list, tuple)):
        return [reference(item) for item in value]
    if isinstance(value, dict):
        return {str(key): reference(item) for key, item in value.items()}
    raise TypeError(f"checkpoint contains unsupported {type(value).__name__}")


class Shape(enum.Enum):
    CIRCLE = "circle"
    COUNT = 3


class Flag(enum.IntEnum):
    ON = 1


class MyList(list):
    pass


class MyDict(dict):
    pass


def _typed(value):
    """``value`` with every scalar tagged by its type, for an exact comparison."""

    if isinstance(value, list):
        return ["list", [_typed(item) for item in value]]
    if isinstance(value, dict):
        return ["dict", [[_typed(k), _typed(v)] for k, v in value.items()]]
    return [type(value).__name__, repr(value)]


SAMPLES = [
    None,
    True,
    0,
    -0.0,
    1.5,
    math.nan,
    -math.inf,
    "Station-x",
    np.float32(0.25),
    np.float64(-math.inf),
    np.int64(7),
    Shape.CIRCLE,
    Shape.COUNT,
    Flag.ON,
    np.arange(4),
    np.array([[0.5, math.nan]]),
    (1, (2.0, None), [True, "a"]),
    [None, False, 3, -0.0, np.float32(1), Shape.CIRCLE, {"k": (1,)}],
    {1: 2, None: [1.0], "n": math.nan, 2.5: np.int32(3)},
    {True: "t", False: -0.0},
    MyList([1, 2.0, MyDict(a=1)]),
    MyDict({"x": MyList([None])}),
    {"deep": [[[[{"v": [np.float64(1e308), -0.0]}]]]]},
]


class SafeCheckpointValueFastPathTest(unittest.TestCase):
    def test_samples_match_the_reference_exactly(self):
        for sample in SAMPLES:
            with self.subTest(sample=repr(sample)[:60]):
                self.assertEqual(
                    _typed(safe_checkpoint_value(sample)), _typed(reference(sample))
                )

    def test_a_real_save_document_matches_the_reference_exactly(self):
        env = MiniMetroEnv(rules_preset="mm-current-1")
        env.reset(seed=11)
        for _ in range(400):
            env.step({"type": "noop"})
        document = serialize_game(env.mediator)
        self.assertEqual(
            _typed(safe_checkpoint_value(document)), _typed(reference(document))
        )

    def test_unsupported_values_raise_the_same_error(self):
        for bad in (
            object(),
            {1, 2},
            np.bool_(True),
            [1, {"a": b"bytes"}],
            {"k": (np.bool_(False),)},
        ):
            with self.subTest(bad=repr(bad)[:40]):
                with self.assertRaises(TypeError) as expected:
                    reference(bad)
                with self.assertRaisesRegex(TypeError, str(expected.exception)):
                    safe_checkpoint_value(bad)


if __name__ == "__main__":
    unittest.main()
