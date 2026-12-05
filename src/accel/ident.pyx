# cython: language_level=3, boundscheck=False, wraparound=False
"""``same_objects(a, b)``: ``all(map(operator.is_, a, b))`` without the calls.

Exactly that expression for every input: ``iter(a)`` then ``iter(b)``, each
step pulls from ``a`` before ``b``, and it stops at the first exhausted
iterator or the first pair that are not the same object. Exceptions from
either iterator propagate unchanged, and the iterators are released in map's
order (the right one first). Exact lists and tuples, whose iteration
cannot run Python code, are compared by pointer directly.

``id_hash_for(globals, builtins)`` makes the entities' ``__hash__``,
``hash(self.id)`` without a Python frame: the same name resolution, attribute
read, hash and errors.
"""

import builtins

from cpython.object cimport PyObject
from cpython.ref cimport Py_XDECREF
from cpython.list cimport PyList_GET_SIZE, PyList_GET_ITEM
from cpython.tuple cimport PyTuple_GET_SIZE, PyTuple_GET_ITEM


cdef extern from "Python.h":
    PyObject* PyIter_Next(object iterator)
    PyObject* PyErr_Occurred()


cdef int _propagate() except -1:
    return -1


cdef inline object _done():
    if PyErr_Occurred() != NULL:
        _propagate()
    return True


cdef inline Py_ssize_t _size(object items):
    if type(items) is list:
        return PyList_GET_SIZE(items)
    return PyTuple_GET_SIZE(items)


cdef inline PyObject* _item(object items, Py_ssize_t index):
    if type(items) is list:
        return PyList_GET_ITEM(items, index)
    return PyTuple_GET_ITEM(items, index)


def same_objects(a, b):
    cdef Py_ssize_t index
    cdef PyObject* left
    cdef PyObject* right
    if (type(a) is list or type(a) is tuple) and (
        type(b) is list or type(b) is tuple
    ):
        index = 0
        while index < _size(a) and index < _size(b):
            if _item(a, index) != _item(b, index):
                return False
            index += 1
        return True
    # Held only by this tuple, as map holds them, so they are released in the
    # same order (last first) and nothing else keeps them alive.
    iterators = (iter(a), iter(b))
    cdef PyObject* left_items = PyTuple_GET_ITEM(iterators, 0)
    cdef PyObject* right_items = PyTuple_GET_ITEM(iterators, 1)
    while True:
        left = PyIter_Next(<object>left_items)
        if left == NULL:
            return _done()
        right = PyIter_Next(<object>right_items)
        if right == NULL:
            Py_XDECREF(left)
            return _done()
        if left != right:
            Py_XDECREF(left)
            Py_XDECREF(right)
            return False
        Py_XDECREF(left)
        Py_XDECREF(right)


cdef object _BUILTIN_HASH = builtins.hash
cdef object _MISSING = object()
# Every ``__hash__`` made here, with the globals and builtins it resolves
# ``hash`` through; unreachable from Python, so it cannot be extended.
cdef list _made = []


def id_hash_for(dict module_globals, dict function_builtins):
    """A ``__hash__`` that does what ``def __hash__(self): return hash(self.id)``
    defined with these globals and builtins does: ``hash`` is looked up in the
    globals, then the builtins (else NameError), before ``self.id`` is read."""

    def __hash__(self):
        resolved = module_globals.get("hash", _MISSING)
        if resolved is _MISSING:
            resolved = function_builtins.get("hash", _MISSING)
            if resolved is _MISSING:
                raise NameError("name 'hash' is not defined")
        if resolved is _BUILTIN_HASH:
            return hash(self.id)
        return resolved(self.id)

    _made.append((__hash__, module_globals, function_builtins))
    return __hash__


def is_plain_id_hash(function):
    """Whether ``function`` was made by ``id_hash_for`` and its ``hash`` is
    currently the builtin, so calling it runs no Python code but ``self.id``."""

    for made, module_globals, function_builtins in _made:
        if made is function:
            return (
                "hash" not in module_globals
                and function_builtins.get("hash", _MISSING) is _BUILTIN_HASH
            )
    return False
