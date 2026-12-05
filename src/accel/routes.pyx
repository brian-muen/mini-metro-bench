# cython: language_level=3, boundscheck=False, wraparound=False
"""``find_shared_path`` without a Python ``Station.__eq__`` call per element.

``station in stations`` on a list compares each element by identity, then by
``element == station``. Where both are exactly ``station_type`` and, at that
moment, its ``__eq__`` is ``shipped_eq`` with its ``shipped_code``
(``self.id == other.id``), that
comparison is evaluated here as the shipped method would (both attribute
reads, ``==``, truth value). Every other element goes through
``PyObject_RichCompareBool``, and anything but an exact list through
``PySequence_Contains``. Each element is held only while it is compared, as
``list.__contains__`` holds it.
"""

from cpython.object cimport PyObject, PyObject_RichCompare, PyObject_RichCompareBool, Py_EQ
from cpython.list cimport PyList_GET_SIZE, PyList_GET_ITEM
from cpython.sequence cimport PySequence_Contains


cdef bint _equal(
    object item, object station, object station_type, object shipped_eq, object shipped_code
) except -1:
    if (
        type(item) is station_type
        and type(station) is station_type
        and station_type.__eq__ is shipped_eq
        and shipped_eq.__code__ is shipped_code
    ):
        return bool(PyObject_RichCompare(item.id, station.id, Py_EQ))
    return PyObject_RichCompareBool(item, station, Py_EQ)


cdef bint _contains(
    object stations,
    object station,
    object station_type,
    object shipped_eq,
    object shipped_code,
) except -1:
    cdef Py_ssize_t index = 0
    cdef bint found
    if type(stations) is not list:
        return PySequence_Contains(stations, station)
    while index < PyList_GET_SIZE(stations):
        item = <object>PyList_GET_ITEM(stations, index)
        found = item is station or _equal(item, station, station_type, shipped_eq, shipped_code)
        item = None
        if found:
            return True
        index += 1
    return False


def find_shared_path(
    paths, station_a, station_b, station_type, shipped_eq, shipped_code
):
    for path in paths:
        stations = path.stations
        if _contains(stations, station_a, station_type, shipped_eq, shipped_code) and _contains(
            stations, station_b, station_type, shipped_eq, shipped_code
        ):
            return path
    return None
