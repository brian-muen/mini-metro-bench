"""The digest kernel writes exactly the canonical document the Python writes.

Skipped when the kernels are not built (``python scripts/build_accel.py``).
"""

import copy
import enum
import os
import random
import sys
import unittest
from unittest import mock

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import state_digest
from env import MiniMetroEnv

_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_KINDS = ("Station", "Passenger", "Path", "Metro", "Carriage")


class _Text(str):
    pass


class _Count(enum.IntEnum):
    ONE = 1


def _outcome(call):
    try:
        return ("returned", call())
    except Exception as error:
        return ("raised", type(error), str(error))


class _Generator:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.ids = [self.entity_id() for _ in range(12)]

    def entity_id(self):
        rng = self.rng
        return f"{rng.choice(_KINDS)}-" + "".join(rng.choices(_ALPHABET, k=22))

    def string(self):
        rng = self.rng
        known = rng.choice(self.ids)
        return rng.choice(
            [
                known,
                known,
                self.entity_id(),
                f"x{known}y",
                f"{known}{rng.choice(self.ids)}",
                known[:-1],
                known + "Z",
                f"é{known}\n",
                "\u2222" + known,
                "Station-" + known,
                "plain",
                "a-b",
                "Station#0",
                "\ud800",
                '"quoted\\"',
                "",
            ]
        )

    def scalar(self):
        rng = self.rng
        return rng.choice(
            [
                lambda: rng.randint(-5, 5),
                lambda: 10**30,
                lambda: rng.uniform(-1e6, 1e6),
                lambda: -0.0,
                lambda: 1e16,
                lambda: True,
                lambda: False,
                lambda: None,
                self.string,
            ]
        )()

    def path_ids(self):
        rng = self.rng
        ids = [rng.choice(self.ids) for _ in range(rng.randint(0, 4))]
        return tuple(ids) if rng.random() < 0.2 else ids

    def value(self, depth):
        rng = self.rng
        roll = rng.random()
        if depth >= 4 or roll < 0.45:
            return self.scalar()
        if roll < 0.7:
            return [self.value(depth + 1) for _ in range(rng.randint(0, 4))]
        if roll < 0.75:
            return tuple(self.value(depth + 1) for _ in range(rng.randint(0, 3)))
        return self.mapping(depth + 1)

    def mapping(self, depth):
        rng = self.rng
        document = {}
        for _ in range(rng.randint(0, 5)):
            key = rng.choice(["timeMs", "pathIds", "a", "b", "z", "Ä", self.string()])
            document[key] = (
                self.path_ids() if key == "pathIds" else self.value(depth + 1)
            )
        return document

    def rare(self, document):
        """One input the kernel must decline (or reproduce) somewhere inside."""

        rng = self.rng
        target = document
        while True:
            children = [v for v in target.values() if type(v) is dict]
            if not children or rng.random() < 0.5:
                break
            target = rng.choice(children)
        key, value = rng.choice(
            [
                ("nan", float("nan")),
                ("inf", float("-inf")),
                ("sub", _Text("Station-" + "A" * 22)),
                ("enum", _Count.ONE),
                ("huge", 10**5000),
                ("pathIds", ["Station#1", "nope"]),
                ("pathIds", [1, 2]),
                ("pathIds", [{"a": 1}]),
                ("pathIds", "Station-" + "B" * 22),
                (rng.choice(self.ids), 1),
                ("Station#0", 2),
                ("deep", _nested(40)),
                ("obj", object()),
                ("set", {1}),
            ]
        )
        target[key] = value
        if rng.random() < 0.3:
            target[3] = "non-str key"


def _nested(depth):
    document = {}
    for _ in range(depth):
        document = {"d": document}
    return document


class _Host:
    """What ``canonical_state_document`` reads besides the save document."""


@unittest.skipIf(state_digest._digest_kernel is None, "digest kernel not built")
class CanonicalDocumentTest(unittest.TestCase):
    def _both(self, document):
        host = _Host()
        outcomes = []
        for kernel in (state_digest._digest_kernel, None):
            with (
                mock.patch.object(state_digest, "_digest_kernel", kernel),
                mock.patch.object(
                    state_digest,
                    "serialize_game",
                    lambda *_args, **_kwargs: copy.deepcopy(document),
                ),
            ):
                outcomes.append(
                    _outcome(lambda: state_digest.canonical_state_document(host))
                )
        return outcomes

    def test_random_documents_give_the_same_text_or_error(self):
        generator = _Generator(1)
        written = 0
        for index in range(3000):
            document = generator.mapping(0)
            if index % 3 == 0:
                generator.rare(document)
            accelerated, plain = self._both(document)
            self.assertEqual(accelerated, plain, document)
            written += (
                state_digest._digest_kernel.canonical(
                    copy.deepcopy(document),
                    state_digest._ENTITY_ID,
                    state_digest._ordinal,
                    state_digest.json.encoder.encode_basestring_ascii,
                    state_digest._HOOK_DEPTH,
                )
                is not None
            )
        # Most documents are written by the kernel, not declined.
        self.assertGreater(written, 1800)

    def test_keys_that_become_equal_keep_the_last_value(self):
        entity_id = "Station-" + "E" * 22
        for document in (
            {entity_id: 1, "Station#0": 2},
            {"Station#0": 2, entity_id: 1},
            {"a": {entity_id: [entity_id], "Station#0": None}},
            # json.loads joins an escaped surrogate pair into one character.
            {"\ud800\udc00": 1, "\U00010000": 2},
            {"\ud800\udc00": 1, "\ue000": 2},
        ):
            with self.subTest(document=document):
                accelerated, plain = self._both(document)
                self.assertEqual(accelerated, plain)
                self.assertEqual(plain[0], "returned")

    def test_game_states_give_the_same_text(self):
        env = MiniMetroEnv(rules_preset="mm-current-1")
        env.reset(seed=4)
        env.step({"type": "create_path", "stations": [0, 1, 2], "loop": True})
        env.step({"type": "create_path", "stations": [2, 0], "loop": False})
        compared = 0
        while not env.mediator.is_game_over and compared < 12:
            for _ in range(400):
                env.step_noop()
            documents = []
            for kernel in (state_digest._digest_kernel, None):
                with mock.patch.object(state_digest, "_digest_kernel", kernel):
                    documents.append(
                        state_digest.canonical_state_document(env.mediator)
                    )
            self.assertEqual(documents[0], documents[1])
            compared += 1
        self.assertGreater(compared, 3)

    def test_a_replaced_helper_runs_the_python(self):
        first, second = "Station-" + "C" * 22, "Station-" + "D" * 22
        # second appears first, so the list's ordinals are out of order.
        document = {"a": second, "pathIds": [first, second]}
        identity = lambda node: node  # noqa: E731
        with mock.patch.object(state_digest, "_sort_path_ids", identity):
            replaced_function = self._both(document)
        helper = state_digest._sort_path_ids
        shipped_code = helper.__code__
        helper.__code__ = identity.__code__
        try:
            replaced_code = self._both(document)
        finally:
            helper.__code__ = shipped_code
        for accelerated, plain in (replaced_function, replaced_code):
            self.assertEqual(accelerated, plain)
            self.assertIn('"pathIds":["Station#1","Station#0"]', plain[1])

    def test_a_played_digest_skips_the_save_schema_walk(self):
        import save_game

        env = MiniMetroEnv(rules_preset="mm-current-6")
        env.reset(seed=300)
        for _ in range(400):
            env.step_noop()
        calls = []
        real = save_game.validate_coerced_save

        def counting(document):
            calls.append(document)
            return real(document)

        with mock.patch.object(save_game, "validate_coerced_save", counting):
            fast = state_digest.canonical_state_document(env.mediator)
        self.assertEqual(len(calls), 0, "the played digest walked the save schema")
        with mock.patch.object(state_digest, "_digest_kernel", None):
            slow = state_digest.canonical_state_document(env.mediator)
        self.assertEqual(fast, slow)

    def test_a_changed_default_runs_the_python(self):
        defaults = state_digest.json.dumps.__kwdefaults__
        defaults["ensure_ascii"] = False
        try:
            accelerated, plain = self._both({"x": "\u00e9"})
        finally:
            defaults["ensure_ascii"] = True
        self.assertEqual(accelerated, plain)
        self.assertEqual(plain, ("returned", '{"x":"\u00e9"}'))


if __name__ == "__main__":
    unittest.main()
