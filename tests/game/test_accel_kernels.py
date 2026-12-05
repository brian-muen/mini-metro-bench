"""The identity and shared-path kernels behave exactly like the Python they shadow.

Skipped when the kernels are not built (``python scripts/build_accel.py``).
"""

import builtins
import copy
import os
import random
import sys
import types
import unittest
from operator import is_
from unittest import mock

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../../src")

import accel
import entity.path as path_module
import progression as progression_module
import route_planner
from entity.get_entity import get_random_station
from entity.station import Station
from geometry.point import Point
from progression import NetworkProgression
from route_planner import RoutePlanner


def _outcome(call):
    try:
        return ("returned", call())
    except Exception as error:
        return ("raised", type(error), str(error))


class _Reversed(list):
    def __iter__(self):
        return reversed(list(list.__iter__(self)))


class _SubStation(Station):
    pass


class _LoggingIterator:
    """Yields ``items``; logs ``name`` when it is released."""

    def __init__(self, name, items, log):
        self.name, self.items, self.log = name, iter(items), log

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.items)

    def __del__(self):
        self.log.append(self.name)


class _Path:
    def __init__(self, stations):
        self.stations = stations


class _NoStations:
    @property
    def stations(self):
        raise LookupError("no stations")


@unittest.skipIf(accel.load("ident") is None, "identity kernel not built")
class SameObjectsTest(unittest.TestCase):
    def test_it_is_all_map_is_for_every_kind_of_input(self):
        rng = random.Random(7)
        pool = [object() for _ in range(4)] + [1, "a", None]

        def raising(items):
            def generate():
                yield from items
                raise ValueError(len(items))

            return generate

        kinds = {
            "list": lambda items: lambda: list(items),
            "tuple": lambda items: lambda: tuple(items),
            "generator": lambda items: lambda: (item for item in items),
            "dict": lambda items: lambda: dict.fromkeys(items),
            "values": lambda items: lambda: dict(enumerate(items)).values(),
            "subclass": lambda items: lambda: _Reversed(items),
            "raising": raising,
        }
        for _ in range(5000):
            left = [rng.choice(pool) for _ in range(rng.randint(0, 5))]
            right = (
                list(left)
                if rng.random() < 0.6
                else [rng.choice(pool) for _ in range(rng.randint(0, 5))]
            )
            make_left = kinds[rng.choice(list(kinds))](left)
            make_right = kinds[rng.choice(list(kinds))](right)
            self.assertEqual(
                _outcome(lambda: accel.same_objects(make_left(), make_right())),
                _outcome(lambda: all(map(is_, make_left(), make_right()))),
            )
        for left, right in ((1, []), ([], 1), (None, None)):
            self.assertEqual(
                _outcome(lambda: accel.same_objects(left, right))[:2],
                _outcome(lambda: all(map(is_, left, right)))[:2],
            )

    def test_iterators_are_released_in_maps_order(self):
        def released(check, left, right):
            log = []

            class Logged:
                def __init__(self, name, items):
                    self.name, self.items = name, items

                def __iter__(self):
                    return _LoggingIterator(self.name, self.items, log)

            result = _outcome(
                lambda: check(Logged("left", left), Logged("right", right))
            )
            return result, log

        for left, right in (([], []), ([1], [2]), ([None], [None]), ([None], [])):
            with self.subTest(left=left, right=right):
                self.assertEqual(
                    released(accel.same_objects, left, right),
                    released(lambda a, b: all(map(is_, a, b)), left, right),
                )


@unittest.skipIf(route_planner._routes_kernel is None, "routes kernel not built")
class SharedPathTest(unittest.TestCase):
    def _python(self, paths, station_a, station_b):
        kernel = route_planner._routes_kernel
        route_planner._routes_kernel = None
        try:
            return RoutePlanner().find_shared_path(paths, station_a, station_b)
        finally:
            route_planner._routes_kernel = kernel

    def test_it_finds_the_same_path_or_error_as_the_python_loop(self):
        rng = random.Random(11)
        stations = [get_random_station() for _ in range(6)]
        twin = copy.copy(stations[0])
        sub = _SubStation.__new__(_SubStation)
        sub.__dict__.update(stations[1].__dict__)
        odd = Station.__new__(Station)
        odd.id = float("nan")
        no_id = Station.__new__(Station)
        pool = stations + [twin, sub, odd, no_id, "Station-x", None]
        for _ in range(5000):
            paths = []
            for _ in range(rng.randint(0, 4)):
                members = rng.sample(pool, rng.randint(0, 5))
                roll = rng.random()
                if roll < 0.1:
                    paths.append(_Path(tuple(members)))
                elif roll < 0.15:
                    paths.append(_NoStations())
                else:
                    paths.append(_Path(members))
            station_a = rng.choice(pool[:-2])
            station_b = rng.choice(pool[:-2])
            planner = RoutePlanner()
            self.assertEqual(
                _outcome(lambda: planner.find_shared_path(paths, station_a, station_b)),
                _outcome(lambda: self._python(paths, station_a, station_b)),
            )

    def test_a_replaced_station_equality_is_honoured(self):
        first, second = get_random_station(), get_random_station()
        paths = [_Path([first])]
        original = Station.__eq__
        Station.__eq__ = lambda self, other: True
        try:
            found = RoutePlanner().find_shared_path(paths, first, second)
        finally:
            Station.__eq__ = original
        self.assertIs(found, paths[0])


class _Count(int):
    def __ge__(self, other):
        return True


class _SubPoint(Point):
    pass


@unittest.skipIf(accel.load("counts") is None, "counts kernel not built")
class CountAtMostTest(unittest.TestCase):
    def test_it_counts_like_the_generator_or_declines(self):
        counts = accel.load("counts")
        rng = random.Random(3)
        values = [0, 1, 5, 7, -3, 2.5, 7.0, float("nan"), float("inf"), 2**70]
        values += [True, False, _Count(4)]
        for _ in range(5000):
            items = [rng.choice(values) for _ in range(rng.randint(0, 6))]
            items = tuple(items) if rng.random() < 0.5 else items
            bound = rng.choice(values)
            counted = counts.count_at_most(items, bound)
            plain = all(type(v) in (int, float) for v in (*items, bound))
            if counted is None:
                self.assertFalse(plain, (items, bound))
                continue
            self.assertTrue(plain, (items, bound))
            self.assertEqual(
                (type(counted), counted),
                (int, sum(1 for item in items if bound >= item)),
            )
        self.assertIsNone(counts.count_at_most(iter([1, 2]), 3))

    def test_unlocked_stations_match_with_and_without_the_kernel(self):
        progression = NetworkProgression(
            num_paths=3,
            path_unlock_milestones=[0, 10, 20],
            num_stations=9,
            initial_num_stations=3,
            station_unlock_milestones=[4, 8, 8, 15],
        )
        for steps in ((), (60, 120, 120.5, 300)):
            progression.station_unlock_steps = steps
            for elapsed in (0, 60, 120, 121, 10**6):
                for deliveries in (0, 8, 15):
                    progression.elapsed_steps = elapsed
                    progression.deliveries = deliveries
                    with_kernel = progression.get_unlocked_num_stations()
                    kernel = progression_module._counts
                    progression_module._counts = None
                    try:
                        without = progression.get_unlocked_num_stations()
                    finally:
                        progression_module._counts = kernel
                    self.assertEqual(with_kernel, without)


@unittest.skipIf(accel.load("lane") is None, "lane kernel not built")
class PointTuplesTest(unittest.TestCase):
    def test_it_is_the_to_tuple_generator_for_exact_points(self):
        lane = accel.load("lane")
        rng = random.Random(5)
        for _ in range(2000):
            points = tuple(
                Point(rng.choice([0, 1.5, -2, 10**30]), rng.uniform(-9, 9))
                for _ in range(rng.randint(0, 5))
            )
            self.assertEqual(
                lane.point_tuples(points, Point),
                tuple(p.to_tuple() for p in points),
            )
        self.assertIsNone(lane.point_tuples([Point(0, 0)], Point))
        self.assertIsNone(lane.point_tuples((Point(0, 0), _SubPoint(1, 1)), Point))

    def test_a_point_with_its_own_to_tuple_is_left_to_python(self):
        lane = accel.load("lane")
        point = Point(1, 2)
        point.to_tuple = lambda: (8, 9)
        self.assertIsNone(lane.point_tuples((Point(0, 0), point), Point))

    def test_a_to_tuple_whose_code_was_replaced_is_honoured(self):
        points = (Point(1, 2), Point(3, 4))
        code = Point.to_tuple.__code__
        Point.to_tuple.__code__ = (lambda self: (8, 9)).__code__
        try:
            self.assertEqual(path_module._point_tuples(points), ((8, 9), (8, 9)))
        finally:
            Point.to_tuple.__code__ = code
        self.assertEqual(path_module._point_tuples(points), ((1, 2), (3, 4)))

    def test_class_level_coordinates_are_left_to_python(self):
        lane = accel.load("lane")
        points = (Point(1, 2), Point(3, 4))
        Point.left = property(lambda self: self.__dict__["left"])
        try:
            self.assertIsNone(lane.point_tuples(points, Point))
        finally:
            del Point.left

    def test_a_class_changed_after_a_checked_call_is_checked_again(self):
        lane = accel.load("lane")

        class Base:
            pass

        class Plain(Base):
            def __init__(self, left, top):
                self.left, self.top = left, top

        points = (Plain(1, 2), Plain(3, 4))
        for name, value in (
            ("top", property(lambda self: 0)),
            ("__getattr__", lambda self, name: 0),
            ("__getattribute__", lambda self, name: 0),
        ):
            for owner in (Plain, Base):
                with self.subTest(name=name, owner=owner.__name__):
                    self.assertEqual(lane.point_tuples(points, Plain), ((1, 2), (3, 4)))
                    setattr(owner, name, value)
                    try:
                        self.assertIsNone(lane.point_tuples(points, Plain))
                    finally:
                        delattr(owner, name)

    def test_an_instance_dict_subclass_is_left_to_python(self):
        lane = accel.load("lane")
        asked = []

        class Recording(dict):
            def __contains__(self, key):
                asked.append(key)
                return False

        point = Point(1, 2)
        point.__dict__ = Recording(point.__dict__)
        self.assertIsNone(lane.point_tuples((Point(0, 0), point), Point))
        self.assertEqual(asked, [])


class _Threshold:
    """A milestone whose comparison changes the deliveries it is compared with."""

    def __init__(self, progression):
        self.progression = progression

    def __le__(self, other):
        self.progression.deliveries = 10
        return other >= 5


class EffectfulComparisonsTest(unittest.TestCase):
    def test_progression_rereads_deliveries_like_the_generator(self):
        progression = NetworkProgression(
            num_paths=1,
            path_unlock_milestones=[0],
            num_stations=9,
            initial_num_stations=3,
            station_unlock_milestones=[0],
        )
        progression.station_unlock_steps = ()
        progression.deliveries = 0
        progression.station_unlock_milestones = [_Threshold(progression), 5]
        self.assertEqual(progression.get_unlocked_num_stations(), 4)

    def test_progression_reads_no_bound_where_the_generator_reads_none(self):
        class Truthy:
            """True to ``if``, but nothing to count."""

            def __bool__(self):
                return True

            def __iter__(self):
                return iter(())

        for steps, bound in (((), "deliveries"), (Truthy(), "elapsed_steps")):
            with self.subTest(bound=bound):
                progression = NetworkProgression(
                    num_paths=1,
                    path_unlock_milestones=[0],
                    num_stations=9,
                    initial_num_stations=3,
                    station_unlock_milestones=[],
                )
                progression.station_unlock_steps = steps
                progression.__dict__.pop(bound, None)
                self.assertFalse(hasattr(progression, bound))
                self.assertEqual(progression.get_unlocked_num_stations(), 3)

    def test_progression_subclasses_read_their_attributes_per_threshold(self):
        class Counting(NetworkProgression):
            reads = 0

            @property
            def deliveries(self):
                Counting.reads += 1
                return 5 * Counting.reads

            @deliveries.setter
            def deliveries(self, value):
                pass

        progression = Counting(
            num_paths=1,
            path_unlock_milestones=[0],
            num_stations=9,
            initial_num_stations=3,
            station_unlock_milestones=[5, 10],
        )
        progression.station_unlock_steps = ()
        Counting.reads = 0
        self.assertEqual(progression.get_unlocked_num_stations(), 5)
        self.assertEqual(Counting.reads, 2)


class _Clearing:
    """Equal to nothing; comparing it empties its list. Dropping it refills it."""

    def __init__(self, stations, refill):
        self.stations, self.refill = stations, refill

    def __eq__(self, other):
        self.stations.clear()
        return False

    def __del__(self):
        self.stations.extend(self.refill)


@unittest.skipIf(route_planner._routes_kernel is None, "routes kernel not built")
class SharedPathEdgeCasesTest(unittest.TestCase):
    def _both(self, make):
        found = []
        for kernel in (route_planner._routes_kernel, None):
            saved = route_planner._routes_kernel
            route_planner._routes_kernel = kernel
            try:
                found.append(_outcome(make))
            finally:
                route_planner._routes_kernel = saved
        return found

    def test_equality_replaced_while_the_paths_are_iterated(self):
        first, second = get_random_station(), get_random_station()
        original = Station.__eq__

        def paths():
            Station.__eq__ = lambda self, other: True
            yield _Path([first])

        def run():
            try:
                found = RoutePlanner().find_shared_path(paths(), first, second)
            finally:
                Station.__eq__ = original
            return None if found is None else found.stations

        accelerated, plain = self._both(run)
        self.assertEqual(accelerated, plain)
        self.assertEqual(plain[0], "returned")
        self.assertIsNotNone(plain[1])

    def test_equality_whose_code_was_replaced(self):
        first, second = get_random_station(), get_random_station()
        code = Station.__eq__.__code__

        def run():
            Station.__eq__.__code__ = (lambda self, other: True).__code__
            try:
                found = RoutePlanner().find_shared_path([_Path([first])], first, second)
            finally:
                Station.__eq__.__code__ = code
            return found is not None

        accelerated, plain = self._both(run)
        self.assertEqual(accelerated, plain)
        self.assertEqual(plain, ("returned", True))

    def test_a_substituted_station_module_is_not_trusted(self):
        class Equal:
            def __eq__(self, other):
                return True

            __hash__ = object.__hash__

        fake = types.SimpleNamespace(
            Station=Equal,
            SHIPPED_EQ=Equal.__eq__,
            SHIPPED_EQ_CODE=Equal.__eq__.__code__,
        )
        first, second = Equal(), Equal()

        def run():
            with mock.patch.dict(sys.modules, {"entity.station": fake}):
                found = RoutePlanner().find_shared_path([_Path([first])], first, second)
            return found is not None

        accelerated, plain = self._both(run)
        self.assertEqual(accelerated, plain)
        self.assertEqual(plain, ("returned", True))

    def test_an_element_is_released_as_soon_as_it_is_compared(self):
        target, filler = get_random_station(), get_random_station()

        def run():
            stations = []
            stations.append(_Clearing(stations, [filler, target]))
            found = RoutePlanner().find_shared_path([_Path(stations)], target, target)
            return found is not None

        accelerated, plain = self._both(run)
        self.assertEqual(accelerated, plain)


@unittest.skipIf(accel.id_hash_for is None, "ident kernel not built")
class IdHashTest(unittest.TestCase):
    def test_entities_hash_their_id_through_the_kernel(self):
        from entity.passenger import Passenger

        self.assertTrue(accel.is_plain_id_hash(Passenger.__hash__))
        self.assertTrue(accel.is_plain_id_hash(Station.__hash__))
        station = get_random_station()
        self.assertEqual(hash(station), hash(station.id))

    def test_it_is_hash_of_the_id_with_the_same_errors(self):
        def python_hash(self):
            return hash(self.id)

        class Holder:
            pass

        class NamedId(str):
            def __hash__(self):
                return 7

        made = accel.id_hash_for(globals(), python_hash.__builtins__)
        for value in ("Passenger-x", NamedId("a"), 3, (1, 2), [1], None, _Missing):
            holder = Holder()
            if value is not _Missing:
                holder.id = value
            with self.subTest(value=value):
                self.assertEqual(_call(made, holder), _call(python_hash, holder))

    def test_hash_is_resolved_like_the_python_global(self):
        class Holder:
            id = "x"

        for function_builtins in (builtins.__dict__, {}):
            namespace = {"__builtins__": function_builtins}
            exec("def python_hash(self):\n    return hash(self.id)", namespace)
            made = accel.id_hash_for(namespace, function_builtins)
            for holder in (Holder(), object()):
                with self.subTest(builtins=bool(function_builtins), holder=holder):
                    python = namespace["python_hash"]
                    self.assertEqual(_call(made, holder), _call(python, holder))
                    namespace["hash"] = lambda value: len(value)
                    self.assertEqual(_call(made, holder), _call(python, holder))
                    self.assertFalse(accel.is_plain_id_hash(made))
                    del namespace["hash"]
            self.assertIs(accel.is_plain_id_hash(made), bool(function_builtins))

    def test_only_hashes_the_kernel_made_count_as_plain(self):
        def lookalike(self):
            return hash(self.id)

        self.assertFalse(accel.is_plain_id_hash(lookalike))
        self.assertFalse(accel.is_plain_id_hash(None))


_Missing = object()


def _call(function, holder):
    try:
        return ("returned", function(holder))
    except Exception as error:  # noqa: BLE001 - the error is the outcome compared
        return ("raised", type(error), str(error))


if __name__ == "__main__":
    unittest.main()
