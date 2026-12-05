# cython: language_level=3
"""``safe_checkpoint_value`` for documents of plain JSON data, or None.

``coerce(value)`` returns ``(result,)`` for an exact dict, list or tuple whose
every container (to a depth of 32) is an exact dict, list or tuple, every key an
exact str, and every scalar None, an exact bool, int or str, or a finite exact
float; ``result`` is what the Python returns for it (new lists and dicts, the
same scalar and key objects). Anything else returns None before any Python code
could run, so the caller's Python coerces the whole value as it always did.

The Python makes one call per nested container level (its comprehensions are
inlined), so it raises ``RecursionError`` where fewer Python frames remain than
the document is deep; the kernel declines there, and the Python raises.
"""

from libc.math cimport isfinite


cdef extern from "Python.h":
    ctypedef struct PyThreadState:
        int py_recursion_remaining
    PyThreadState* PyThreadState_Get()


class _Decline(Exception):
    pass


cdef object _copy(object value, int depth, int* deepest):
    kind = type(value)
    if value is None or kind is bool or kind is int or kind is str:
        return value
    if kind is float:
        if isfinite(<double>value):
            return value
        raise _Decline
    if depth >= 32:
        raise _Decline
    if depth > deepest[0]:
        deepest[0] = depth
    if kind is list or kind is tuple:
        return [_copy(item, depth + 1, deepest) for item in value]
    if kind is dict:
        result = {}
        for key, item in (<dict>value).items():
            if type(key) is not str:
                raise _Decline
            result[key] = _copy(item, depth + 1, deepest)
        return result
    raise _Decline


def coerce(value):
    cdef int deepest = 0
    kind = type(value)
    if kind is not dict and kind is not list and kind is not tuple:
        return None
    try:
        result = _copy(value, 0, &deepest)
    except _Decline:
        return None
    # A container at depth d is reached by the Python's d-th nested call, which
    # needs d frames left; keep a margin, since declining is always exact.
    if PyThreadState_Get().py_recursion_remaining < deepest + 2:
        return None
    return (result,)
