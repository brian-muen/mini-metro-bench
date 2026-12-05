"""``pure_service_action`` restores what the 781d3f8 eager snapshot restored.

The reference below is that commit's snapshot and restore, verbatim. Twin
hosts run the same query, one through ``pure_service_action`` and one through
the reference, and their states must agree object for object afterwards
(identity, not ``==``: an equal but different object must still be put back).
The changes include the cases a skip-if-unchanged check could miss: equal but
distinct keys and fields, reordering, in-place list edits, and RNG draws.

Writes outside the queried metro and station are a documented boundary: the
reference also snapshotted every other plan and holder, the fast path does not
(the oracle's only plan write is ``get_next_station`` on riders it queries),
so no change below touches them.
"""

import os
import random
import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import passenger_capacity
from passenger_capacity import pure_service_action
from travel_plan import TravelPlan

_MISSING = object()
_PLAN_FIELDS = ("next_path", "next_station", "next_station_idx")


def _reference_snapshot(host, metro, station):
    mapping = host.travel_plans
    plans, seen = [], set()
    for plan in mapping.values():
        if id(plan) in seen:
            continue
        seen.add(id(plan))
        fields = tuple(
            (name, hasattr(plan, name), getattr(plan, name, _MISSING))
            for name in _PLAN_FIELDS
        )
        node_path = getattr(plan, "node_path", _MISSING)
        nodes = tuple(node_path) if isinstance(node_path, list) else _MISSING
        plans.append((plan, fields, node_path, nodes))
    holders = [host]
    holders.extend(getattr(host, "stations", ()))
    holders.extend(getattr(host, "metros", ()))
    holders.extend((station, metro))
    saved_holders, seen = [], set()
    for holder in holders:
        passengers = getattr(holder, "passengers", _MISSING)
        if not isinstance(passengers, list) or id(passengers) in seen:
            continue
        seen.add(id(passengers))
        saved_holders.append((holder, passengers, tuple(passengers)))
    python_random = host.context.python_random
    bit_generator = host.context.numpy_random.bit_generator
    return {
        "mapping": mapping,
        "items": tuple(mapping.items()),
        "plans": plans,
        "holders": saved_holders,
        "python_random": python_random,
        "python_state": python_random.getstate(),
        "bit_generator": bit_generator,
        "numpy_state": deepcopy(bit_generator.state),
    }


def _reference_restore(host, snapshot):
    mapping = snapshot["mapping"]
    host.travel_plans = mapping
    dict.clear(mapping)
    dict.update(mapping, snapshot["items"])
    for plan, fields, node_path, nodes in snapshot["plans"]:
        for name, existed, value in fields:
            if existed:
                setattr(plan, name, value)
            else:
                try:
                    delattr(plan, name)
                except AttributeError:
                    pass
        if node_path is not _MISSING:
            plan.node_path = node_path
            list.clear(node_path)
            list.extend(node_path, nodes)
    for holder, passengers, contents in snapshot["holders"]:
        holder.passengers = passengers
        list.clear(passengers)
        list.extend(passengers, contents)
    snapshot["python_random"].setstate(snapshot["python_state"])
    snapshot["bit_generator"].state = deepcopy(snapshot["numpy_state"])


def reference_service_action(host, metro, station, nodes):
    snapshot = _reference_snapshot(host, metro, station)
    try:
        return passenger_capacity.next_service_action(
            host, metro, station, nodes, mutate_travel_plans=False
        )
    finally:
        _reference_restore(host, snapshot)


class Key:
    """A passenger stand-in that is equal to any Key with the same name."""

    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Key) and other.name == self.name

    def __hash__(self):
        return hash(self.name)


class EqualToAll:
    def __eq__(self, other):
        return True

    __hash__ = object.__hash__


class Host:
    def __init__(self, change):
        self.change = change
        self.keys = [Key(f"p{i}") for i in range(4)]
        self.node_path = [SimpleNamespace(station=object()) for _ in range(3)]
        self.plans = [TravelPlan(list(self.node_path)) for _ in self.keys]
        self.plans[1] = SimpleNamespace(
            next_path=None, next_station=None, next_station_idx=0, node_path=[]
        )
        self.travel_plans = dict(zip(self.keys, self.plans))
        self.metro = SimpleNamespace(passengers=self.keys[:2])
        self.station = SimpleNamespace(passengers=self.keys[2:])
        self.passengers = list(self.keys)
        self.context = SimpleNamespace(
            python_random=random.Random(7), numpy_random=np.random.default_rng(7)
        )

    def get_unloading_candidates_for_metro(self, metro, station):
        self.change(self)
        return [], []

    def can_board_at_station(self, metro, station):
        return False


def _labels(host):
    labels = {id(host): "host", id(host.metro): "metro", id(host.station): "station"}
    labels[id(host.travel_plans)] = "mapping"
    labels[id(host.context.python_random)] = "python_random"
    for i, key in enumerate(host.keys):
        labels[id(key)] = f"key{i}"
    for i, plan in enumerate(host.plans):
        labels[id(plan)] = f"plan{i}"
        labels[id(plan.node_path)] = f"plan{i}.node_path"
    for i, node in enumerate(host.node_path):
        labels[id(node)] = f"node{i}"
        labels[id(node.station)] = f"node{i}.station"
    for name in ("passengers",):
        for owner in ("host", "metro", "station"):
            target = host if owner == "host" else getattr(host, owner)
            labels[id(getattr(target, name))] = f"{owner}.{name}"
    return labels


def _fingerprint(host, labels):
    def label(value):
        if value is None or type(value) in (bool, int, str):
            return repr(value)
        return labels.get(id(value), f"new {type(value).__name__}")

    plans = []
    for plan in host.plans:
        node_path = getattr(plan, "node_path", None)
        plans.append(
            (
                label(plan),
                tuple((name, label(value)) for name, value in vars(plan).items()),
                label(node_path),
                tuple(map(label, node_path or ())),
            )
        )
    return (
        label(host.travel_plans),
        tuple((label(k), label(v)) for k, v in host.travel_plans.items()),
        tuple(plans),
        tuple(
            (label(holder.passengers), tuple(map(label, holder.passengers)))
            for holder in (host, host.metro, host.station)
        ),
        label(host.context.python_random),
        host.context.python_random.getstate(),
        host.context.numpy_random.bit_generator.state,
    )


def _nested_query(host):
    inner = Host(lambda inner_host: None)
    inner.context = host.context
    pure_service_action(inner, inner.metro, inner.station, {})
    host.context.python_random.random()
    pure_service_action(inner, inner.metro, inner.station, {})


def _save_draw_restore(host):
    rng = host.context.python_random
    state = rng.getstate()
    rng.random()
    rng.setstate(state)
    rng.random()


def _replace_last_key_with_equal_copy(host):
    last = host.keys[-1]
    plan = host.travel_plans.pop(last)
    host.travel_plans[Key(last.name)] = plan


def _reorder(host):
    first = host.keys[0]
    host.travel_plans[first] = host.travel_plans.pop(first)


def _raise_after_drawing(host):
    host.context.python_random.random()
    host.travel_plans.pop(host.keys[0])
    host.plans[0].get_next_station()
    raise RuntimeError("query failed")


CHANGES = {
    "nothing": lambda host: None,
    "insert": lambda host: host.travel_plans.__setitem__(Key("new"), object()),
    "delete": lambda host: host.travel_plans.pop(host.keys[1]),
    "swap value": lambda host: host.travel_plans.__setitem__(
        host.keys[2], TravelPlan([])
    ),
    "equal key": _replace_last_key_with_equal_copy,
    "reorder": _reorder,
    "rebind mapping": lambda host: setattr(host, "travel_plans", {}),
    "equal field": lambda host: setattr(host.plans[0], "next_station", EqualToAll()),
    "equal field, plain plan": lambda host: setattr(
        host.plans[1], "next_station", EqualToAll()
    ),
    "added field": lambda host: setattr(host.plans[0], "extra", 1),
    "deleted field": lambda host: delattr(host.plans[0], "next_path"),
    "next station": lambda host: host.plans[0].get_next_station(),
    "node path edit": lambda host: host.plans[0].node_path.reverse(),
    "node path rebind": lambda host: setattr(
        host.plans[0], "node_path", list(host.plans[0].node_path)
    ),
    "holder reorder": lambda host: host.station.passengers.reverse(),
    "holder rebind": lambda host: setattr(host.metro, "passengers", []),
    "python draw": lambda host: host.context.python_random.shuffle(list(range(9))),
    "python save, draw, restore, draw": _save_draw_restore,
    "python reseed": lambda host: host.context.python_random.seed(99),
    "nested query": _nested_query,
    "numpy draw": lambda host: host.context.numpy_random.random(),
    "raise": _raise_after_drawing,
}


def _run(action, change, prepare=None):
    host = Host(change)
    labels = _labels(host)
    if prepare is not None:
        prepare(host)
    try:
        outcome = ("returned", action(host, host.metro, host.station, {}))
    except Exception as error:  # noqa: BLE001 - the error is the compared outcome
        outcome = ("raised", type(error).__name__, str(error))
    return outcome, _fingerprint(host, labels)


class PureServiceRestoreTest(unittest.TestCase):
    def test_every_change_ends_as_the_eager_restore_left_it(self):
        for name, change in CHANGES.items():
            with self.subTest(change=name):
                self.assertEqual(
                    _run(pure_service_action, change),
                    _run(reference_service_action, change),
                    f"after the {name!r} change the fast restore differs from 781d3f8",
                )

    def test_a_non_list_node_path_fails_like_the_eager_restore(self):
        def none_path(host):
            host.plans[0].node_path = None

        def nothing(host):
            return None

        fast = _run(pure_service_action, nothing, prepare=none_path)[0]
        self.assertEqual(
            fast, _run(reference_service_action, nothing, prepare=none_path)[0]
        )
        self.assertEqual(fast[:2], ("raised", "TypeError"))


if __name__ == "__main__":
    unittest.main()
