"""The state digest's faster pipeline gives the old document, text and errors.

``serialize_game`` validates its coerced document without coercing it again
unless a key coerced to a str subclass, and ``canonical_state_document``
numbers ids with one ``findall`` and sorts ``pathIds`` while decoding unless a
sort fails. Each is compared here with a verbatim copy of the old code, which
``_old_pipeline`` swaps back in, over real games and malformed inputs.
"""

import json
import math
import os
import re
import sys
import unittest
from contextlib import contextmanager
from enum import Enum
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import numpy as np

import save_game
import save_schema
from env import MiniMetroEnv
from harness.game import TurnClock, advance_turn
from recursive_checkpoint_schema import coerced_document, safe_checkpoint_value
from save_game import serialize_game
from state_digest import canonical_state_document
from tests.game.scripted_line_driver import churn_lines, connect_neighbours

_OLD_PLAIN_TYPES = (bool, int, str)
_OLD_ENTITY_ID = re.compile(
    r"(Station|Passenger|Path|Metro|Carriage)-[2-9A-HJ-NP-Za-km-z]{22}"
)


def _old_safe_checkpoint_value(value):
    if value is None or type(value) in _OLD_PLAIN_TYPES:
        return value
    kind = type(value)
    if kind is list or kind is tuple:
        return [
            item
            if item is None or type(item) in _OLD_PLAIN_TYPES
            else _old_safe_checkpoint_value(item)
            for item in value
        ]
    if kind is dict:
        return {
            str(key): item
            if item is None or type(item) in _OLD_PLAIN_TYPES
            else _old_safe_checkpoint_value(item)
            for key, item in value.items()
        }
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
    if isinstance(value, Enum):
        return _old_safe_checkpoint_value(value.value)
    if isinstance(value, np.ndarray):
        return _old_safe_checkpoint_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_old_safe_checkpoint_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _old_safe_checkpoint_value(item) for key, item in value.items()
        }
    raise TypeError(f"checkpoint contains unsupported {type(value).__name__}")


@contextmanager
def _old_pipeline():
    """``serialize_game`` as it was: coerce, then ``validate_save`` coerces again."""

    with (
        mock.patch.object(
            save_game,
            "coerced_document",
            lambda raw: (_old_safe_checkpoint_value(raw), False),
        ),
        mock.patch.object(
            save_schema, "safe_checkpoint_value", _old_safe_checkpoint_value
        ),
    ):
        yield


def _old_canonical(mediator):
    with _old_pipeline():
        raw = serialize_game(mediator)
    unlock_steps = getattr(mediator, "station_unlock_steps", ())
    if unlock_steps:
        raw["stationUnlockSteps"] = list(unlock_steps)
    demand = getattr(mediator, "london_demand", None)
    if demand is not None:
        raw["londonDemand"] = demand.checkpoint()
        raw["unboundedQueues"] = [
            getattr(s, "unbounded_waiting", False) for s in mediator.all_stations
        ]
    text = json.dumps(raw, allow_nan=False)
    ordinals = {}

    def stable(match):
        return ordinals.setdefault(match.group(0), f"{match.group(1)}#{len(ordinals)}")

    document = _old_sort_id_sets(json.loads(_OLD_ENTITY_ID.sub(stable, text)))
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def _old_sort_id_sets(node):
    def ordinal(entity_id):
        return int(entity_id.rpartition("#")[2])

    if isinstance(node, dict):
        return {
            key: sorted(value, key=ordinal)
            if key == "pathIds" and isinstance(value, list)
            else _old_sort_id_sets(value)
            if isinstance(value, (dict, list))
            else value
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _old_sort_id_sets(item) if isinstance(item, (dict, list)) else item
            for item in node
        ]
    return node


def _old_serialize(mediator):
    with _old_pipeline():
        return serialize_game(mediator)


def _typed(node):
    if isinstance(node, dict):
        return (
            "dict",
            tuple(
                (type(key).__name__, key, _typed(value)) for key, value in node.items()
            ),
        )
    if isinstance(node, list):
        return ("list", tuple(_typed(item) for item in node))
    return (type(node).__name__, repr(node))


def _outcome(function, mediator):
    try:
        result = function(mediator)
    except Exception as error:
        return ("raised", type(error).__name__, str(error))
    return ("returned", _typed(result))


class _Renamed(str):
    def __str__(self):
        return "renamed"


class _Poison(str):
    def __str__(self):
        raise TypeError("a second coercion fails")


class _Key:
    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


def _play(preset, seed, minutes, churn=False):
    env = MiniMetroEnv(rules_preset=preset)
    env.reset(seed=seed)
    clock = TurnClock()
    turn = 0
    while env.mediator.time_ms < minutes * 60_000 and not env.mediator.is_game_over:
        connect_neighbours(env)
        if churn:
            churn_lines(env, turn)
        advance_turn(env, 5_000, clock)
        turn += 1
        yield env.mediator


class StateDigestFastPathTest(unittest.TestCase):
    def _assert_same(self, mediator):
        self.assertEqual(
            _outcome(serialize_game, mediator), _outcome(_old_serialize, mediator)
        )
        self.assertEqual(
            _outcome(canonical_state_document, mediator),
            _outcome(_old_canonical, mediator),
        )

    def _check_game(self, preset, seed, minutes, churn=False):
        path_ids = 0
        for mediator in _play(preset, seed, minutes, churn):
            self._assert_same(mediator)
            document, idempotent = coerced_document(serialize_game(mediator))
            self.assertTrue(idempotent)
            self.assertEqual(_typed(document), _typed(serialize_game(mediator)))
            path_ids += sum(
                len(node["pathIds"]) > 1
                for plan in document["travelPlans"].values()
                for node in plan["nodePath"]
            )
        return path_ids

    def test_london_documents_match_the_old_pipeline(self):
        self.assertGreater(self._check_game("mm-current-6", 300, minutes=6), 0)

    def test_classic_line_churn_documents_match_the_old_pipeline(self):
        self._check_game("mm-current-1", 7, minutes=6, churn=True)

    def test_malformed_extras_decode_as_before(self):
        mediator = list(_play("mm-current-6", 300, minutes=1))[-1]
        cases = {
            "a duplicate key discards a bad set": [{1: {"pathIds": ["bad"]}, "1": 0}],
            "a duplicate key discards a good set": [
                {1: {"pathIds": ["a#2", "b#1"]}, "1": {"pathIds": ["bad"]}}
            ],
            "a set of non-ordinals": [{"pathIds": ["bad"]}],
            "a set of numbers": [{"pathIds": [3, 1]}],
            "a set holding a set": [{"pathIds": [{"pathIds": ["a#2", "b#1"]}]}],
            "a set holding one list": [{"pathIds": [["a#1"]]}],
            "a bad set below a good one": [
                {"pathIds": ["a#2", "b#1"], "x": {"pathIds": ["bad"]}}
            ],
            "sortable sets": [
                {"pathIds": ["a#2", "b#1"], "x": {"pathIds": "not a list"}},
                {"pathIds": {"pathIds": ["c#9", "d#3"]}},
            ],
        }
        for case, extras in cases.items():
            with self.subTest(case=case):
                mediator.station_unlock_steps = extras
                self._assert_same(mediator)
        mediator.station_unlock_steps = []

    def test_deep_or_subclassed_extras_take_the_old_walk(self):
        class Items(list):
            pass

        class Mapping(dict):
            def values(self):
                raise RuntimeError("json reads items(), never values()")

        def nested(depth):
            node = 0
            for _ in range(depth):
                node = {"x": node}
            return node

        mediator = list(_play("mm-current-1", 7, minutes=1))[-1]
        for depth in (30, 40, 1200, 5000):
            with self.subTest(depth=depth):
                mediator.station_unlock_steps = [nested(depth)]
                self._assert_same(mediator)
        for case, extras in {
            "a list subclass": [Items([{"pathIds": ["a#2", "b#1"]}])],
            "a list subclass holding deep extras": [Items([nested(1200)])],
            "a dict subclass": [Mapping(x={"pathIds": ["a#2", "b#1"]})],
        }.items():
            with self.subTest(case=case):
                mediator.station_unlock_steps = extras
                self._assert_same(mediator)
        mediator.station_unlock_steps = []
        nested = 0
        for _ in range(1200):
            nested = [nested]
        mediator.station_unlock_steps = [nested]
        with self.assertRaises(RecursionError):
            canonical_state_document(mediator)
        mediator.station_unlock_steps = []

    def test_keys_coercing_to_str_subclasses_validate_as_before(self):
        mediator = list(_play("mm-current-1", 7, minutes=1))[-1]
        context = mediator.context
        state = context.numpy_random.bit_generator.state
        for case, key in {
            "a key whose second coercion fails": _Key(_Poison("x")),
            "a key whose second coercion renames it": _Key(_Renamed("x")),
            "a key coercing to an exact str": _Key("extra"),
        }.items():
            with self.subTest(case=case):
                mediator.context = SimpleNamespace(
                    python_random=context.python_random,
                    numpy_random=SimpleNamespace(
                        bit_generator=SimpleNamespace(state={**state, key: 1})
                    ),
                )
                try:
                    self._assert_same(mediator)
                finally:
                    mediator.context = context

    def test_coerced_document_flags_only_str_subclass_keys(self):
        self.assertTrue(coerced_document({"a": {3: [1.5, (2,)]}, 4: None})[1])
        self.assertTrue(coerced_document({_Key("x"): 1})[1])
        self.assertFalse(coerced_document({"a": [{_Key(_Renamed("x")): 1}]})[1])
        self.assertTrue(coerced_document({_Renamed("x"): 1})[1])

    def test_floats_in_containers_coerce_as_before(self):
        class Measured(float):
            pass

        value = (
            1.5,
            -0.0,
            float("inf"),
            float("nan"),
            np.float64(2.5),
            Measured(3.5),
            {"k": -0.0, "n": float("-inf"), "m": Measured(0.25)},
        )
        self.assertEqual(
            _typed(safe_checkpoint_value(value)),
            _typed(_old_safe_checkpoint_value(value)),
        )

    def test_re_coercing_keeps_non_finite_markers_and_negative_zero(self):
        document = safe_checkpoint_value(
            {"a": float("nan"), "b": -0.0, "c": (1, 2.5, True, None), 3: "x"}
        )
        self.assertEqual(_typed(safe_checkpoint_value(document)), _typed(document))


if __name__ == "__main__":
    unittest.main()
