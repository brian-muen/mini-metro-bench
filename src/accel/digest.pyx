# cython: language_level=3, boundscheck=False, wraparound=False
"""``canonical(raw, pattern, ordinal, encode, limit)``: ``state_digest``'s
canonical document in one walk.

``canonical_state_document`` dumps the raw save document to JSON, replaces each
entity id (``pattern``) with ``<Kind>#<n>`` in first-appearance order, decodes
it sorting every ``pathIds`` list by ``ordinal``, and dumps it again with sorted
keys and compact separators. This walks ``raw`` once in the first dump's order
(insertion order, each key before its value), substitutes ids in each string,
and writes the second dump directly with the encoder's own string function
(``encode``). Matching per string finds the text's matches: an id is a name,
a dash and 22 letters or digits, none of which a JSON escape can supply or
split, and no quote.

It returns None, and the caller runs the Python, for anything else: a container
other than an exact dict, list or tuple, a key other than an exact str, a
scalar other than an exact str, int, finite float, bool or None, a string
holding a surrogate (``json.loads`` joins an escaped pair), two keys of
one object that become equal, a ``pathIds`` list of anything but strings, a
document nested deeper than ``limit``, or any exception (the Python then
raises it where it always did).
"""

from cpython.object cimport PyObject_Repr
from libc.math cimport isfinite


class _Decline(Exception):
    pass


cdef bint _has_surrogate(str text):
    cdef Py_UCS4 character
    for character in text:
        if 0xD800 <= character <= 0xDFFF:
            return True
    return False


cdef class _Walk:
    cdef dict ordinals
    # Each ordinal made, to its number: what ``ordinal`` returns for it.
    cdef dict numbers
    # Each string seen, to its substituted form: every id in it already has
    # its ordinal, so substituting it again gives the same string.
    cdef dict names
    cdef dict texts
    cdef object sub
    cdef object ordinal
    cdef object encode
    cdef object replace
    cdef int limit

    def __init__(self, pattern, ordinal, encode, int limit):
        self.ordinals = {}
        self.numbers = {}
        self.names = {}
        self.texts = {}
        self.sub = pattern.sub
        self.ordinal = ordinal
        self.encode = encode
        self.replace = self._replace
        self.limit = limit

    def _replace(self, match):
        entity_id = match.group(0)
        found = self.ordinals.get(entity_id)
        if found is None:
            number = len(self.ordinals)
            found = f"{match.group(1)}#{number}"
            self.ordinals[entity_id] = found
            self.numbers[found] = number
        return found

    cdef str substitute(self, str text):
        found = self.names.get(text)
        if found is None:
            if not text.isascii() and _has_surrogate(text):
                # json.loads joins an escaped surrogate pair into one character,
                # so such a key can merge with another or sort elsewhere.
                raise _Decline
            found = self.sub(self.replace, text) if "-" in text else text
            self.names[text] = found
        return found

    cdef str encoded(self, str text):
        """The dump's text for string ``text`` after substitution."""

        found = self.texts.get(text)
        if found is None:
            found = self.encode(self.substitute(text))
            self.texts[text] = found
        return found

    cdef object node(self, object value, int depth):
        """The value's text in the canonical dump, or None to decline."""

        kind = type(value)
        if kind is str:
            return self.encoded(value)
        if kind is int or kind is float:
            # The encoder writes exact ints and floats with their type's repr.
            if kind is float and not isfinite(value):
                return None
            return PyObject_Repr(value)
        if kind is bool:
            return "true" if value else "false"
        if value is None:
            return "null"
        if depth >= self.limit:
            return None
        if kind is dict:
            return self.mapping(value, depth)
        if kind is list or kind is tuple:
            parts = []
            for item in value:
                text = self.node(item, depth + 1)
                if text is None:
                    return None
                parts.append(text)
            return "[" + ",".join(parts) + "]"
        return None

    cdef object mapping(self, dict value, int depth):
        cdef dict items = {}
        for key, item in value.items():
            if type(key) is not str:
                return None
            name = self.substitute(key)
            if name in items:
                return None
            if name == "pathIds" and (type(item) is list or type(item) is tuple):
                text = self.path_ids(item)
            else:
                text = self.node(item, depth + 1)
            if text is None:
                return None
            items[name] = (key, text)
        parts = []
        for name in sorted(items):
            key, text = items[name]
            parts.append(self.encoded(key) + ":" + text)
        return "{" + ",".join(parts) + "}"

    cdef object path_ids(self, object ids):
        """The list sorted by ``ordinal``, stably, as ``sorted`` would: an
        ordinal this walk made is ``<Kind>#<n>`` with key ``n``; any other
        string is keyed by ``ordinal`` itself, which may raise."""

        keyed = []
        cdef Py_ssize_t position = 0
        for entity_id in ids:
            if type(entity_id) is not str:
                return None
            name = self.substitute(entity_id)
            key = self.numbers.get(name)
            if key is None:
                key = self.ordinal(name)
            keyed.append((key, position, name))
            position += 1
        keyed.sort()
        return "[" + ",".join([self.encoded(name) for _, _, name in keyed]) + "]"


def canonical(raw, pattern, ordinal, encode, int limit):
    try:
        return _Walk(pattern, ordinal, encode, limit).node(raw, 0)
    except Exception:
        return None
