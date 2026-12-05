"""Own a C graph snapshot as CPU tensors and lazily materialize selected edits."""

from __future__ import annotations

import ctypes

import numpy as np
import torch

from env_observation_extras import OFFER_KIND_CODES
from rl.edit_actions import (
    EDIT_KINDS,
    ROUTE_KINDS,
    apply_route_edit,
    edit_action,
)
from rl.graph import (
    CANDIDATE_SCALARS,
    CANDIDATE_SLOTS,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    LINE_FEATURES,
    MAX_LINES,
    NEAREST,
    SHAPE_CODES,
    STATION_FEATURES,
    EditGraph,
)
from rl.native_edits import NativeEdits


class _Graph(ctypes.Structure):
    _fields_ = [
        *[
            (name, ctypes.c_int)
            for name in (
                "stations_n",
                "lines_n",
                "edges_n",
                "membership_n",
                "candidates_n",
            )
        ],
        *[
            (name, ctypes.POINTER(ctypes.c_float))
            for name in (
                "stations",
                "lines",
                "global_features",
                "edge_features",
                "candidate_scalars",
            )
        ],
        *[
            (name, ctypes.POINTER(ctypes.c_int64))
            for name in (
                "edge_index",
                "membership",
                "candidate_kind",
                "candidate_slots",
                "candidate_offer",
                "edits",
            )
        ],
    ]


_LAYOUT_OK = (
    (
        STATION_FEATURES,
        LINE_FEATURES,
        GLOBAL_FEATURES,
        EDGE_FEATURES,
        CANDIDATE_SCALARS,
        len(EDIT_KINDS),
        len(OFFER_KIND_CODES),
        MAX_LINES,
        NEAREST,
        SHAPE_CODES,
    )
    == (26, 15, 14, 10, 8, 16, 5, 8, 6, 9)
    and EDIT_KINDS
    == (
        "create",
        "extend",
        "insert",
        "drop",
        "close_loop",
        "open_loop",
        "remove_line",
        "assign_locomotive",
        "unassign_locomotive",
        "cancel_unassignment",
        "attach_carriage",
        "detach_carriage",
        "choose_offer",
        "place_interchange",
        "wait",
        "move_train",
    )
    and CANDIDATE_SLOTS == 5
    and OFFER_KIND_CODES
    == {
        name: i
        for i, name in enumerate(
            ("new_line", "locomotive", "carriage", "tunnel", "interchange")
        )
    }
)
def _bind_graph_lib(lib):
    if getattr(lib, "_csim_graph_bound", False):
        return
    lib.csim_graph_new.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.csim_graph_new.restype = ctypes.POINTER(_Graph)
    lib.csim_graph_free.argtypes = [ctypes.POINTER(_Graph)]
    lib.csim_graph_free.restype = None
    lib._csim_graph_bound = True


def build_native_graph(env):
    """No observation dicts; tensors own copies before C frees the snapshot."""
    if env.world is None:
        raise RuntimeError("native graph needs a reset CsimEnv; call reset(seed) first")
    if not _LAYOUT_OK:
        raise RuntimeError(
            "C graph layout v3 differs from the Python policy; update the C port and tensor-match tests"
        )
    env._ensure_week()
    lib = env.lib
    _bind_graph_lib(lib)
    bounds = env.placement_bounds()
    codes = env.offer_codes()
    reason = ctypes.create_string_buffer(384)
    handle = lib.csim_graph_new(
        env.world,
        (ctypes.c_double * 4)(*bounds),
        (ctypes.c_int * len(codes))(*codes),
        len(codes),
        reason,
        len(reason),
    )
    if not handle:
        raise RuntimeError(f"C graph snapshot failed: {reason.value.decode()}")
    try:
        raw = handle.contents
        s, line_count, e, m, c = (
            raw.stations_n,
            raw.lines_n,
            raw.edges_n,
            raw.membership_n,
            raw.candidates_n,
        )

        def array(name, rows, columns=None):
            count = rows if columns is None else rows * columns
            value = np.ctypeslib.as_array(getattr(raw, name), shape=(count,)).copy()
            return value if columns is None else value.reshape(rows, columns)

        def tensor(name, rows, columns=None):
            return torch.from_numpy(array(name, rows, columns))

        return EditGraph(
            stations=tensor("stations", s, STATION_FEATURES),
            lines=tensor("lines", line_count, LINE_FEATURES),
            global_features=tensor("global_features", GLOBAL_FEATURES),
            edge_index=tensor("edge_index", e, 2).T.contiguous(),
            edge_features=tensor("edge_features", e, EDGE_FEATURES),
            membership=tensor("membership", m, 2).T.contiguous(),
            candidate_kind=tensor("candidate_kind", c),
            candidate_slots=tensor("candidate_slots", c, CANDIDATE_SLOTS),
            candidate_scalars=tensor("candidate_scalars", c, CANDIDATE_SCALARS),
            candidate_offer=tensor("candidate_offer", c),
            candidates=NativeEdits(array("edits", c, 7)),
        )
    finally:
        lib.csim_graph_free(handle)


def graph_action(graph, edit):
    """Convert one native candidate without reconstructing a city observation."""
    if edit.kind not in ROUTE_KINDS:
        return edit_action(edit, {})
    selected = graph.membership[1] == edit.line
    route = graph.membership[0, selected].tolist()
    new, loop = apply_route_edit(route, bool(graph.lines[edit.line, 0]), edit)
    return {
        "type": "replace_path",
        "path_index": edit.line,
        "stations": new,
        "loop": loop,
    }
