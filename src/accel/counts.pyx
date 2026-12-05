# cython: language_level=3, boundscheck=False, wraparound=False
"""``sum(1 for item in items if bound >= item)`` for plain numbers."""


def count_at_most(items, bound):
    """How many of ``items`` are ``<= bound``, or None outside plain numbers.

    Only an exact list or tuple of exact ``int``/``float`` against an exact
    ``int``/``float`` bound, where no comparison can run Python code.
    """

    cdef Py_ssize_t count = 0
    if type(items) is not list and type(items) is not tuple:
        return None
    if type(bound) is not int and type(bound) is not float:
        return None
    for item in items:
        if type(item) is not int and type(item) is not float:
            return None
    for item in items:
        if bound >= item:
            count += 1
    return count
