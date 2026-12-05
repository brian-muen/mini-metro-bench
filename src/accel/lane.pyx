# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""``line_geometry.LaneMetrics``'s per-tick methods in C doubles, bit for bit.

Every number used is a Python float (an IEEE double, so each C operation is
the Python one, with fused multiply-add disabled at build time) or an int
below 2**24 in magnitude, for which every intermediate the Python code forms
in exact integers stays below 2**53, so it is exact here too, and int/int true
division is the correctly rounded quotient that double division of exact
operands gives. Anything else returns None and the Python method runs.
``math.dist``, ``math.atan2``, ``math.degrees`` and ``math.isclose`` are
CPython 3.13's own algorithms (``vector_norm`` for two coordinates with its
fma, ``m_atan2``, ``x * radToDeg``, ``math_isclose_impl``).
"""

from libc.float cimport DBL_MIN
from libc.math cimport INFINITY, NAN, atan2, copysign, fabs, fma, frexp, isinf, isnan, ldexp, sqrt
from libc.stdlib cimport free, malloc

cdef double _PI = 3.14159265358979323846
cdef double _RAD_TO_DEG = 180.0 / 3.14159265358979323846


cdef inline bint _exact(object value, double *out):
    cdef type kind = type(value)
    if kind is float:
        out[0] = <double>value
        return True
    if kind is int and -16777216 < value < 16777216:
        out[0] = <double><long long>value
        return True
    return False


cdef inline bint _point(object point, double *x, double *y):
    if type(point) is not tuple or len(<tuple>point) != 2:
        return False
    return _exact((<tuple>point)[0], x) and _exact((<tuple>point)[1], y)


cdef double _norm2(double a, double b):
    cdef double mx = 0.0, x, h, scale, csum = 1.0, frac1 = 0.0, frac2 = 0.0
    cdef double prhi, prlo, smhi, smlo
    cdef double vec[2]
    cdef bint found_nan = isnan(a) or isnan(b)
    cdef int max_e, i
    if a > mx:
        mx = a
    if b > mx:
        mx = b
    if isinf(mx):
        return mx
    if found_nan:
        return NAN
    if mx == 0.0:
        return mx
    vec[0] = a
    vec[1] = b
    frexp(mx, &max_e)
    if max_e < -1023:
        return DBL_MIN * _norm2(a / DBL_MIN, b / DBL_MIN)
    scale = ldexp(1.0, -max_e)
    for i in range(2):
        x = vec[i] * scale
        prhi = x * x
        prlo = fma(x, x, -prhi)
        smhi = csum + prhi
        smlo = (csum - smhi) + prhi
        csum = smhi
        frac1 += prlo
        frac2 += smlo
    h = sqrt(csum - 1.0 + (frac1 + frac2))
    prhi = -h * h
    prlo = fma(-h, h, -prhi)
    smhi = csum + prhi
    smlo = (csum - smhi) + prhi
    csum = smhi
    frac1 += prlo
    frac2 += smlo
    x = csum - 1.0 + (frac1 + frac2)
    h += x / (2.0 * h)
    return h / scale


cdef double _atan2(double y, double x):
    if isnan(x) or isnan(y):
        return NAN
    if isinf(y):
        if isinf(x):
            if copysign(1.0, x) == 1.0:
                return copysign(0.25 * _PI, y)
            return copysign(0.75 * _PI, y)
        return copysign(0.5 * _PI, y)
    if isinf(x) or y == 0.0:
        if copysign(1.0, x) == 1.0:
            return copysign(0.0, y)
        return copysign(_PI, y)
    return atan2(y, x)


cdef bint _isclose(double a, double b):
    cdef double diff
    if a == b:
        return True
    if isinf(a) or isinf(b):
        return False
    diff = fabs(b - a)
    return (diff <= fabs(1e-09 * b) or diff <= fabs(1e-09 * a)) or diff <= 0.0


cdef class Lane:
    cdef double *legs  # ax, ay, dx, dy, length_squared per leg
    cdef double *lengths
    cdef double *before
    cdef Py_ssize_t count

    def __dealloc__(self):
        free(self.legs)
        free(self.lengths)
        free(self.before)


def build(tuple legs, tuple lengths, tuple before):
    """A Lane for a LaneMetrics' cached tuples, or None if one is not exact."""

    cdef Lane lane = Lane.__new__(Lane)
    cdef Py_ssize_t n = len(legs), i, j
    cdef double value
    if n == 0 or len(lengths) != n or len(before) != n:
        return None  # a lane of no legs: the Python raises IndexError
    lane.count = n
    lane.legs = <double *>malloc((n * 5 + 1) * sizeof(double))
    lane.lengths = <double *>malloc((n + 1) * sizeof(double))
    lane.before = <double *>malloc((n + 1) * sizeof(double))
    if lane.legs == NULL or lane.lengths == NULL or lane.before == NULL:
        return None  # out of memory: decline, and the caller runs its Python
    for i in range(n):
        leg = legs[i]
        if type(leg) is not tuple or len(<tuple>leg) != 5:
            return None
        for j in range(4):
            if not _exact((<tuple>leg)[j], &value):
                return None
            lane.legs[i * 5 + j] = value
        item = (<tuple>leg)[4]
        if type(item) is int and -2251799813685248 < item < 2251799813685248:
            value = <double><long long>item  # a square sum of the ints above
        elif not _exact(item, &value):
            return None
        lane.legs[i * 5 + 4] = value
        if type(lengths[i]) is not float:
            return None
        lane.lengths[i] = <double>lengths[i]
        item = before[i]
        if type(item) is float:
            lane.before[i] = <double>item
        elif type(item) is int and item == 0:
            lane.before[i] = 0.0  # sum() of no legs; 0 + x equals 0.0 + x
        else:
            return None
    return lane


cdef bint _locate(Lane lane, double px, double py, Py_ssize_t *index, double *fraction_out):
    cdef double ax, ay, dx, dy, length_squared, fraction, gap
    cdef double best_fraction = 0.0, best_gap = INFINITY
    cdef Py_ssize_t best_index = 0, i
    cdef double *v
    for i in range(lane.count):
        v = lane.legs + i * 5
        ax = v[0]
        ay = v[1]
        dx = v[2]
        dy = v[3]
        length_squared = v[4]
        if length_squared <= 0:
            fraction = 0.0
        else:
            fraction = ((px - ax) * dx + (py - ay) * dy) / length_squared
            fraction = fraction if fraction < 1.0 else 1.0
            fraction = fraction if fraction > 0.0 else 0.0
        gap = _norm2(fabs(px - (ax + dx * fraction)), fabs(py - (ay + dy * fraction)))
        if gap < best_gap - 1e-12:
            best_index = i
            best_fraction = fraction
            best_gap = gap
    index[0] = best_index
    fraction_out[0] = best_fraction
    return True


def locate(Lane lane, object position):
    cdef double px, py, fraction
    cdef Py_ssize_t index
    if not _point(position, &px, &py):
        return None
    _locate(lane, px, py, &index, &fraction)
    return index, fraction


def distance_from_start(Lane lane, object position):
    cdef double px, py, fraction
    cdef Py_ssize_t index
    if not _point(position, &px, &py):
        return None
    _locate(lane, px, py, &index, &fraction)
    return lane.before[index] + fraction * lane.lengths[index]


cdef inline bint _distance(object distance, double *out):
    return _exact(distance, out)


def point_at_distance(Lane lane, tuple points, object distance):
    cdef double remaining, length, fraction, ax, ay, bx, by
    cdef Py_ssize_t i
    if len(points) != lane.count + 1 or not _distance(distance, &remaining):
        return None
    remaining = remaining if remaining > 0.0 else 0.0
    for i in range(lane.count):
        length = lane.lengths[i]
        if remaining <= length and length > 0:
            fraction = remaining / length
            if not _point(points[i], &ax, &ay) or not _point(points[i + 1], &bx, &by):
                return None
            return (ax + (bx - ax) * fraction, ay + (by - ay) * fraction)
        remaining -= length
    return points[lane.count]


def heading_at_distance(Lane lane, tuple points, object distance, object forward=True):
    cdef double remaining, length, ax, ay, bx, by, dx, dy, heading
    cdef Py_ssize_t i, chosen = -1
    if type(forward) is not bool:
        return None
    if len(points) != lane.count + 1 or not _distance(distance, &remaining):
        return None
    remaining = remaining if remaining > 0.0 else 0.0
    for i in range(lane.count):
        length = lane.lengths[i]
        if length <= 0:
            continue
        chosen = i
        if (remaining < length) if forward else (remaining <= length):
            break
        remaining -= length
    if chosen < 0:
        return 0.0
    if not _point(points[chosen], &ax, &ay) or not _point(points[chosen + 1], &bx, &by):
        return None
    if forward:
        dx = bx - ax
        dy = by - ay
    else:
        dx = ax - bx
        dy = ay - by
    heading = _atan2(dy, dx) * _RAD_TO_DEG
    return 180.0 if _isclose(heading, -180.0) else heading


cdef extern from "Python.h":
    ctypedef struct PyTypeObject:
        unsigned int tp_version_tag


cdef object _checked_type = None
cdef unsigned int _checked_tag = 0


cdef bint _plain_point_type(object point_type):
    """No class in ``point_type``'s MRO but ``object`` defines ``left``, ``top``
    or an attribute hook. A passing class is remembered with its version tag,
    which CPython clears whenever the class or a base changes and never reuses."""

    global _checked_type, _checked_tag
    cdef unsigned int tag
    if type(point_type) is not type:
        return False
    tag = (<PyTypeObject*>point_type).tp_version_tag
    if tag != 0 and point_type is _checked_type and tag == _checked_tag:
        return True
    mro = (<type>point_type).__mro__
    if mro[len(mro) - 1] is not object:
        return False
    for index in range(len(mro) - 1):
        attributes = (<type>mro[index]).__dict__
        if (
            "left" in attributes
            or "top" in attributes
            or "__getattribute__" in attributes
            or "__getattr__" in attributes
        ):
            # A class-level coordinate or attribute hook: a read runs code.
            return False
    if tag != 0:
        _checked_type, _checked_tag = point_type, tag
    return True


def point_tuples(polyline, point_type):
    """``tuple(p.to_tuple() for p in polyline)`` for a tuple of exact ``point_type``.

    The caller has checked that ``point_type.to_tuple`` is the shipped
    ``(self.left, self.top)``. Only plain instance coordinates and no
    per-instance ``to_tuple``, so no read here can run code. None otherwise.
    """

    cdef Py_ssize_t i, count
    if type(polyline) is not tuple:
        return None
    if not _plain_point_type(point_type):
        return None
    count = len(polyline)
    for i in range(count):
        point = polyline[i]
        if type(point) is not point_type:
            return None
        attributes = point.__dict__
        if type(attributes) is not dict or "to_tuple" in attributes:
            return None
    result = [None] * count
    for i in range(count):
        point = polyline[i]
        result[i] = (point.left, point.top)
    return tuple(result)


cdef object _Point = None


cdef double _py_min(double left, double right):
    if right < left:
        return right
    return left


cdef double _py_max(double left, double right):
    if right > left:
        return right
    return left


cdef bint _finite(double value):
    return not isnan(value) and not isinf(value)


def coast_bent(metro, dt_ms, dist, travelled, degrees, forward, lane, points, stop, bint dry=False):
    """Apply ``move_metro``'s bent coast, or None so the Python runs.

    The coast is the branch that never asks ``stop`` and does not reach the
    segment end this tick: speed eases toward ``max_speed``, then the train
    moves along ``lane``. Braking, a non-callable stop, an arrival, and any
    value that is not a finite exact float stay with the Python, which also
    runs when this returns None. Writes happen in the Python's order. A dry
    call returns ``(speed, heading, point)`` and writes nothing, or
    ``("brake",)`` when the train must brake and will not arrive this tick.
    """

    global _Point
    cdef double speed, max_speed, accel, decel, distance, along, heading, dt
    cdef double stopping, projected, travel, step
    cdef bint ask
    if type(forward) is not bool or lane is None:
        return None
    if not (
        _exact(metro.speed, &speed)
        and _exact(metro.max_speed, &max_speed)
        and _exact(metro.acceleration_per_ms, &accel)
        and _exact(metro.deceleration_per_ms, &decel)
        and _exact(dist, &distance)
        and _exact(travelled, &along)
        and _exact(degrees, &heading)
        and _exact(dt_ms, &dt)
    ):
        return None
    if not (
        _finite(speed) and _finite(max_speed) and _finite(accel) and _finite(decel)
        and _finite(distance) and _finite(along) and _finite(heading) and _finite(dt)
    ):
        return None
    if decel > 0.0:
        stopping = (speed * speed) / (2.0 * decel)
    else:
        stopping = 0.0
    projected = speed
    if projected < max_speed:
        projected = _py_min(max_speed, projected + accel * dt)
    elif projected > max_speed:
        projected = _py_max(max_speed, projected - decel * dt)
    travel = ((speed + projected) / 2.0) * dt
    ask = distance <= stopping
    if not ask:
        ask = not (distance > travel)
    if stop is not False and (not callable(stop) or ask):
        return None
    if not (distance > travel):
        return None
    # A dry call is the quiet tick's check. It returns the writes instead of
    # applying them. Braking, which will not reach the station this tick,
    # returns ``("brake",)`` so the caller can move that train in Python
    # without replaying the passenger step.
    if dry:
        if ask:
            return ("brake",)
        step = travel if forward else -travel
        xy = lane.point_at_distance(points, along + step)
        if type(xy) is not tuple or len(<tuple>xy) != 2:
            return None
        return (projected, degrees, xy)
    step = travel if forward else -travel
    metro.just_arrived_and_stopped = False
    metro.shape.set_degrees(degrees)
    metro.speed = projected
    metro.current_station = None
    if _Point is None:
        from geometry.point import Point
        _Point = Point
    metro.position = _Point(*lane.point_at_distance(points, along + step))
    return True


def commit_coast(metro, token):
    """Write a dry ``coast_bent`` result, in that function's order.

    ``token`` is the tuple a dry coast returned. The quiet tick measured the
    hop once; applying it here does not measure it again.
    """

    global _Point
    speed, degrees, xy = token
    metro.just_arrived_and_stopped = False
    metro.shape.set_degrees(degrees)
    metro.speed = speed
    metro.current_station = None
    if _Point is None:
        from geometry.point import Point

        _Point = Point
    metro.position = _Point(*xy)
    return True


def coast_prepared(metro, dt_ms, polyline, points, lane, stop, bint dry=False):
    """Measure a cached bent hop and coast it, or None so Python runs.

    ``points`` and ``lane`` belong to ``polyline``. Vertex coordinates are
    compared here; a moved vertex returns None before any write, and so does
    a hop this function will not coast. Python then rebuilds or brakes.
    """

    cdef double px, py, travelled, total, remaining, heading
    cdef double fraction
    cdef Py_ssize_t i, count, index
    cdef object kernel, built, point_type, point, cached
    if type(polyline) is not tuple or type(points) is not tuple:
        return None
    count = len(polyline)
    if count == 0 or count != len(points):
        return None
    point_type = type(polyline[0])
    if not _plain_point_type(point_type):
        return None
    for i in range(count):
        point = polyline[i]
        cached = points[i]
        if (
            type(point) is not point_type
            or type(cached) is not tuple
            or len(<tuple>cached) != 2
            or not _exact(point.left, &px)
            or not _exact(point.top, &py)
            or point.left != (<tuple>cached)[0]
            or point.top != (<tuple>cached)[1]
        ):
            return None
    point = metro.position
    if (
        type(point) is not point_type
        or not _exact(point.left, &px)
        or not _exact(point.top, &py)
    ):
        return None
    kernel = getattr(lane, "_kernel", None)
    built = getattr(lane, "_built_from", None)
    if (
        type(kernel) is not Lane
        or type(built) is not tuple
        or len(<tuple>built) != 3
        or (<tuple>built)[0] is not getattr(lane, "_legs", None)
        or (<tuple>built)[1] is not getattr(lane, "_lengths", None)
        or (<tuple>built)[2] is not getattr(lane, "_before", None)
    ):
        return None
    if not _exact(lane.total, &total) or not _finite(total):
        return None
    _locate(<Lane>kernel, px, py, &index, &fraction)
    travelled = (<Lane>kernel).before[index] + fraction * (<Lane>kernel).lengths[index]
    forward = metro.is_forward
    if type(forward) is not bool or not _finite(travelled):
        return None
    if forward:
        remaining = total - travelled
        if not _finite(remaining):
            return None
        if remaining < 0.0:
            remaining = 0.0
    else:
        remaining = travelled
    heading_value = heading_at_distance(<Lane>kernel, points, travelled, forward)
    if heading_value is None or not _exact(heading_value, &heading):
        return None
    return coast_bent(
        metro, dt_ms, remaining, travelled, heading_value, forward, lane, points, stop, dry
    )
