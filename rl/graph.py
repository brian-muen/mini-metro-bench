"""Structured ``MiniMetroEnv`` state -> graph tensors plus edit-candidate indices.

Nodes are stations and lines plus one global vector. Edges join consecutive stations
on each line (both directions) and each station to its nearest stations whether or
not a line joins them, so a station's embedding knows its neighbourhood before it is
served. Candidates come from ``edit_actions.enumerate_edits`` and are described by
the slots they touch (line, two anchor stations, target station, source line) and a
few distances, which is where the scored-edit head gets its spatial bias. A
``move_train`` candidate's line is the line it drops the train on, its anchors the
hop's two stations, its target the station the train heads to, and its source line
the line the train leaves; its extra scalars describe the train.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Sequence

import torch

from env_observation_extras import OFFER_KIND_CODES
from rl.edit_actions import EDIT_KINDS, Edit, enumerate_edits, line_trains, routes

SHAPE_CODES = 9  # ShapeType values are "1".."8"; 0 is unused
MAX_LINES = 8
NEAREST = 6
STATION_FEATURES = 8 + 2 * SHAPE_CODES
LINE_FEATURES = 7 + MAX_LINES
GLOBAL_FEATURES = 9 + len(OFFER_KIND_CODES)
EDGE_FEATURES = 2 + MAX_LINES
# d_a, d_b, d_ab, detour; then, for move_train only: train load, carriages,
# distance from the train to the drop's target station, and same-line flag.
CANDIDATE_SCALARS = 8
BASE_CANDIDATE_SCALARS = 4  # what every candidate's main score reads
CANDIDATE_SLOTS = 5
KIND_INDEX = {kind: i for i, kind in enumerate(EDIT_KINDS)}
SHOP_KINDS = ("choose_offer", "place_interchange")
# Upper edges (ms) of the "then let time run" bins; the last bin is open-ended.
GAP_BIN_EDGES_MS = (0, 1000, 2500, 5000, 10000, 20000, 40000)


@dataclass
class EditGraph:
    """One state's tensors. Index -1 in a candidate slot means "unused"."""

    stations: torch.Tensor  # (S, STATION_FEATURES)
    lines: torch.Tensor  # (L, LINE_FEATURES)
    global_features: torch.Tensor  # (GLOBAL_FEATURES,)
    edge_index: torch.Tensor  # (2, E) station -> station
    edge_features: torch.Tensor  # (E, EDGE_FEATURES)
    membership: torch.Tensor  # (2, M) station index, line index
    candidate_kind: torch.Tensor  # (C,)
    candidate_slots: (
        torch.Tensor
    )  # (C, 5): line, anchor a, anchor b, target, source line
    candidate_scalars: torch.Tensor  # (C, CANDIDATE_SCALARS)
    candidate_offer: torch.Tensor  # (C,) offer kind code or -1
    candidates: Sequence[Edit]

    def to(self, device):
        """Move feature/index tensors, retaining CPU candidate metadata."""
        return EditGraph(
            **{
                field.name: value.to(device) if torch.is_tensor(value) else value
                for field in fields(self)
                for value in [getattr(self, field.name)]
            }
        )


def gap_bin(gap_ms: int) -> int:
    for index, edge in enumerate(GAP_BIN_EDGES_MS):
        if gap_ms <= edge:
            return index
    return len(GAP_BIN_EDGES_MS)


def build_graph(state: Dict[str, Any]) -> EditGraph:
    """Tensors for ``state`` (a raw or ``indexed_state`` structured observation)."""

    stations = state["stations"]
    if not stations:
        raise ValueError("state has no stations; a graph needs at least one node")
    lines = routes(state)
    if len(lines) > MAX_LINES:
        raise ValueError(
            f"state has {len(lines)} lines but the encoder supports {MAX_LINES}; "
            "raise MAX_LINES (and retrain) for this rules preset"
        )
    x0, y0, x1, y1 = _bounds(state)
    scale = max(x1 - x0, y1 - y0, 1.0)
    xy = [
        ((s["position"][0] - x0) / scale, (s["position"][1] - y0) / scale)
        for s in stations
    ]
    edges, edge_rows = _edges(lines, xy)
    candidates = enumerate_edits(state)
    slots, scalars, offers = _candidate_tensors(
        state, candidates, lines, xy, (x0, y0, scale)
    )
    membership = [(s, line) for line, (route, _) in enumerate(lines) for s in route]
    return EditGraph(
        stations=torch.tensor(_station_rows(state, lines, xy), dtype=torch.float32),
        lines=torch.tensor(_line_rows(state, lines), dtype=torch.float32).reshape(
            len(lines), LINE_FEATURES
        ),
        global_features=torch.tensor(_global_row(state, lines), dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_features=torch.tensor(edge_rows, dtype=torch.float32).reshape(
            -1, EDGE_FEATURES
        ),
        membership=torch.tensor(membership, dtype=torch.long)
        .reshape(-1, 2)
        .T.contiguous(),
        candidate_kind=torch.tensor(
            [KIND_INDEX[c.kind] for c in candidates], dtype=torch.long
        ),
        candidate_slots=torch.tensor(slots, dtype=torch.long).reshape(
            -1, CANDIDATE_SLOTS
        ),
        candidate_scalars=torch.tensor(scalars, dtype=torch.float32).reshape(
            -1, CANDIDATE_SCALARS
        ),
        candidate_offer=torch.tensor(offers, dtype=torch.long),
        candidates=candidates,
    )


def _code(value: Any) -> int:
    code = int(getattr(value, "value", value))
    if not 0 <= code < SHAPE_CODES:
        raise ValueError(f"shape code {code!r} is outside 0..{SHAPE_CODES - 1}")
    return code


def _bounds(state: Dict[str, Any]) -> Sequence[float]:
    bounds = (state.get("world") or {}).get("placement_bounds")
    if bounds:
        return bounds
    xs = [s["position"][0] for s in state["stations"]]
    ys = [s["position"][1] for s in state["stations"]]
    return min(xs), min(ys), max(xs), max(ys)


def _station_rows(state, lines, xy) -> List[List[float]]:
    threshold = max(1, int(state["overcrowding"]["threshold"]))
    limit = max(1, int(state["overcrowding"]["limit_ms"] or 1))
    waiting = [[0.0] * SHAPE_CODES for _ in state["stations"]]
    index = state["index"]["station_id_to_index"]
    for passenger in state["passengers"]:
        where, holder = passenger["location"] or (None, None)
        if where == "station":
            dest = _code(passenger["destination_shape_type"])
            waiting[index[holder]][dest] += 1.0 / threshold
    served = [0] * len(state["stations"])
    ends = [0] * len(state["stations"])
    for route, loop in lines:
        for s in route:
            served[s] += 1
        if not loop:
            ends[route[0]] += 1
            ends[route[-1]] += 1
    rows = []
    for s, station in enumerate(state["stations"]):
        shape = [0.0] * SHAPE_CODES
        shape[_code(station["shape_type"])] = 1.0
        rows.append(
            [
                xy[s][0],
                xy[s][1],
                station["passenger_count"] / threshold,
                station["overcrowding_ms"] / limit,
                float(bool(station.get("is_interchange"))),
                served[s] / MAX_LINES,
                float(served[s] == 0),
                ends[s] / 2.0,
                *shape,
                *waiting[s],  # riders waiting here, by destination shape
            ]
        )
    return rows


def _line_rows(state, lines) -> List[List[float]]:
    by_path: Dict[str, List[dict]] = {}
    for metro in state["metros"]:
        by_path.setdefault(metro["path_id"], []).append(metro)
    rows = []
    for line, (route, loop) in enumerate(lines):
        trains = by_path.get(state["paths"][line]["id"], [])
        slot = [0.0] * MAX_LINES
        slot[line] = 1.0
        capacity = sum(m["capacity"] for m in trains) or 1
        rows.append(
            [
                float(loop),
                len(route) / 16.0,
                len(trains) / 4.0,
                sum(len(m["carriage_ids"]) for m in trains) / 4.0,
                sum(len(m["passenger_ids"]) for m in trains) / capacity,
                sum(m["unassignment_queued"] for m in trains) / 4.0,
                float(not trains),
                *slot,
            ]
        )
    return rows


def _global_row(state, lines) -> List[float]:
    fleet = state["fleet"]
    limits = state["line_limits"]
    weekly = state.get("weekly") or {}
    offers = [0.0] * len(OFFER_KIND_CODES)
    for offer in weekly.get("offers", []) if weekly.get("pending") else []:
        offers[OFFER_KIND_CODES[offer["kind"]]] = 1.0
    return [
        state["time_ms"] / 600_000.0,
        weekly.get("week_index", 0) / 10.0,
        float(bool(weekly.get("pending"))),
        fleet["locomotives_available"] / 4.0,
        fleet["carriages_available"] / 4.0,
        (limits["unlocked"] - len(lines)) / MAX_LINES,
        (weekly.get("interchange") or {}).get("inventory", 0) / 2.0,
        len(state["stations"]) / 64.0,
        float(state.get("is_game_over", False)),
        *offers,
    ]


def _edges(lines, xy):
    edges, rows = [], []
    for line, (route, loop) in enumerate(lines):
        hops = list(zip(route, route[1:])) + ([(route[-1], route[0])] if loop else [])
        for a, b in hops:
            slot = [0.0] * MAX_LINES
            slot[line] = 1.0
            for src, dst in ((a, b), (b, a)):
                edges.append((src, dst))
                rows.append([1.0, _distance(xy, src, dst), *slot])
    n = len(xy)
    for a in range(n):
        ax, ay = xy[a]
        dists = [
            ((xy[b][0] - ax) ** 2 + (xy[b][1] - ay) ** 2, b)
            for b in range(n)
            if b != a
        ]
        dists.sort()
        for sq, b in dists[:NEAREST]:
            edges.append((b, a))
            rows.append([0.0, math.sqrt(sq), *([0.0] * MAX_LINES)])
    return edges, rows


def _distance(xy, a: int, b: int) -> float:
    return math.dist(xy[a], xy[b])


def _candidate_tensors(state, candidates: List[Edit], lines, xy, frame):
    slots, scalars, offers = [], [], []
    weekly_offers = (state.get("weekly") or {}).get("offers", [])
    kind_of = {o["index"]: OFFER_KIND_CODES[o["kind"]] for o in weekly_offers}
    trains: Dict[int, Any] = {}
    for edit in candidates:
        line, a, b, target, source = edit.line, None, None, edit.station, None
        train_scalars = [0.0] * 4
        if edit.kind == "move_train":
            if edit.line not in trains:
                trains[edit.line] = line_trains(state, edit.line)
            metro = trains[edit.line][edit.train]
            route, loop = lines[edit.to_line]
            a, b = route[edit.hop], route[(edit.hop + 1) % len(route)]
            target = a if edit.at < 0.5 else b
            line, source = edit.to_line, edit.line
            train_scalars = [
                len(metro["passenger_ids"]) / max(1, metro["capacity"]),
                len(metro["carriage_ids"]) / 4.0,
                _train_distance(metro, xy[target], frame),
                float(edit.to_line == edit.line),
            ]
        if edit.kind == "create":
            a, target = edit.station, edit.other
        elif edit.kind == "extend":
            route = lines[line][0]
            a = route[0] if edit.end == "head" else route[-1]
        elif edit.kind == "insert":
            route = lines[line][0]
            a, b = route[edit.position - 1], route[edit.position % len(route)]
        elif edit.kind == "drop":
            route, loop = lines[line]
            target = route[edit.position]
            if edit.position > 0 or loop:
                a = route[edit.position - 1]
            if edit.position < len(route) - 1 or loop:
                b = route[(edit.position + 1) % len(route)]
        elif edit.kind in ("close_loop", "open_loop"):
            route = lines[line][0]
            a, b = route[0], route[-1]
        d_a = _distance(xy, a, target) if a is not None and target is not None else 0.0
        d_b = _distance(xy, b, target) if b is not None and target is not None else 0.0
        d_ab = _distance(xy, a, b) if a is not None and b is not None else 0.0
        detour = d_a + d_b - d_ab if b is not None and target is not None else 0.0
        slots.append([_slot(line), _slot(a), _slot(b), _slot(target), _slot(source)])
        scalars.append([d_a, d_b, d_ab, detour, *train_scalars])
        offers.append(
            kind_of.get(edit.offer, -1) if edit.kind == "choose_offer" else -1
        )
    return slots, scalars, offers


def _train_distance(metro, target_xy, frame) -> float:
    """Normalised distance from a train to a station; 0 when it has no position."""
    if metro.get("position") is None:
        return 0.0
    x0, y0, scale = frame
    x, y = metro["position"]
    return math.dist(((x - x0) / scale, (y - y0) / scale), target_xy)


def _slot(value: int | None) -> int:
    return -1 if value is None else int(value)
