"""Ship a list of rollout ``Decision``s between processes as a few large tensors.

Pickling one ``EditGraph`` per decision costs about 11 small tensors plus the
Python ``Edit`` candidate list, i.e. ~25-40 MB and ~17k tensor rebuilds per
128 late-game decisions. ``PackedSteps`` concatenates every field across the
decisions, narrows index fields to int16, and drops ``candidates`` (learning
reads only tensors; ``collate`` widens indices back to int64). Unpickling
returns a plain ``list`` of ``Decision`` whose graphs are views into the
packed tensors, so callers see the same structure as before.
"""

from __future__ import annotations

import torch

from rl.graph import EditGraph
from rl.grpo_rollout import Decision

# Field, concatenation dim, and whether it holds indices that fit in int16.
_FIELDS = (
    ("stations", 0, False),
    ("lines", 0, False),
    ("edge_index", 1, True),
    ("edge_features", 0, False),
    ("membership", 1, True),
    ("candidate_kind", 0, True),
    ("candidate_slots", 0, True),
    ("candidate_scalars", 0, False),
    ("candidate_offer", 0, True),
)
# Which per-graph size each field is split by: S, L, E, E, M, C, C, C, C.
_SIZE_COLUMN = {
    "stations": 0,
    "lines": 1,
    "edge_index": 2,
    "edge_features": 2,
    "membership": 3,
    "candidate_kind": 4,
    "candidate_slots": 4,
    "candidate_scalars": 4,
    "candidate_offer": 4,
}
_INT16 = (-32768, 32767)


def _narrow(value: torch.Tensor) -> torch.Tensor:
    if value.numel() and _INT16[0] <= int(value.min()) and int(value.max()) <= _INT16[1]:
        return value.to(torch.int16)
    return value.to(torch.int32)


def pack(steps) -> dict:
    graphs = [s.graph for s in steps]
    sizes = torch.tensor(
        [
            [
                g.stations.shape[0],
                g.lines.shape[0],
                g.edge_index.shape[1],
                g.membership.shape[1],
                g.candidate_kind.shape[0],
            ]
            for g in graphs
        ],
        dtype=torch.int64,
    ).reshape(-1, 5)
    packed = {"sizes": sizes}
    for name, dim, index in _FIELDS:
        value = torch.cat([getattr(g, name) for g in graphs], dim=dim)
        packed[name] = _narrow(value) if index else value
    packed["global_features"] = torch.stack([g.global_features for g in graphs])
    packed["support"] = torch.cat([s.support for s in steps])
    packed["action"] = [s.action for s in steps]
    packed["duration"] = [s.duration for s in steps]
    packed["old_log_prob"] = [s.old_log_prob for s in steps]
    return packed


def unpack(packed: dict) -> list:
    sizes = packed["sizes"]
    n = sizes.shape[0]
    if n == 0:
        return []
    columns = sizes.T.tolist()
    parts = {
        name: torch.split(packed[name], columns[_SIZE_COLUMN[name]], dim=dim)
        for name, dim, _ in _FIELDS
    }
    support = torch.split(packed["support"], columns[4])
    global_features = packed["global_features"].unbind(0)
    steps = []
    for i in range(n):
        graph = EditGraph(
            **{name: parts[name][i] for name, _, _ in _FIELDS},
            global_features=global_features[i],
            candidates=(),
        )
        steps.append(
            Decision(
                graph,
                support[i],
                packed["action"][i],
                packed["duration"][i],
                packed["old_log_prob"][i],
            )
        )
    return steps


class PackedSteps(list):
    """A ``list`` of ``Decision`` that pickles as packed tensors and unpickles as a plain list."""

    def __reduce__(self):
        return unpack, (pack(self),)
