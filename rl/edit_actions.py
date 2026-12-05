"""Single-step edit vocabulary for the scored-candidate graph policy.

A policy scores a list of small edits (grow a line by one station, drop one, add a
train, or ``wait``: do nothing now) instead of emitting whole ``MiniMetroEnv`` routes. ``enumerate_edits`` lists
the edits that are structurally valid in a structured state, ``edit_action`` turns
one into the env action that performs it, and ``decompose_action`` splits a recorded
action into the edit sequence with the same result. Decompositions are proposals:
``edit_dataset`` replays them and keeps only those whose game state digest matches
the original action's.

Structural validity covers what the structured state shows (free line slots, which
stations a line visits, fleet counts, weekly offers). A few rules depend on train
positions and riders (a train on a removed stretch, a rider heading to a dropped
station) or tunnel geometry; the env rejects those without changing state, so a
caller tries the next-best candidate.

Under drop-point rules (the structured state lists each line's ``metro_ids``),
``move_train`` picks a running train up and drops it on a hop of any line, as
``move_locomotive`` does. The drop is ``at`` 0.1 (just past the hop's first station,
heading back to it) or 0.9 (just short of its second, heading on): the two drops the
expert agents use for about 94% of their train moves. Other drops have no edit form.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

ROUTE_KINDS = ("extend", "insert", "drop", "close_loop", "open_loop")
LINE_KINDS = (
    "remove_line",
    "assign_locomotive",
    "unassign_locomotive",
    "cancel_unassignment",
    "attach_carriage",
    "detach_carriage",
)
EDIT_KINDS = (
    "create",
    *ROUTE_KINDS,
    *LINE_KINDS,
    "choose_offer",
    "place_interchange",
    "wait",
    # Appended last so the C graph port's numeric kind codes (0..14) stay valid.
    "move_train",
)
MOVE_DROPS = (0.1, 0.9)
# A recorded drop this close to a hop's end is labelled as the nearer edit drop
# (0.02 -> 0.1, 0.985 -> 0.9): the same "just past the station, heading back" or
# "just short of the next one" move. The edit lands the train a few pixels from
# the expert's spot, so its rows verify at network level, not exact.
MOVE_DROP_SNAP = 0.2


def snapped_drop(at: float) -> float | None:
    """The edit drop a recorded ``at`` is labelled as, or None if it has no edit form."""

    if at in MOVE_DROPS:
        return at
    if 0.0 <= at <= MOVE_DROP_SNAP:
        return MOVE_DROPS[0]
    if 1.0 - MOVE_DROP_SNAP <= at <= 1.0:
        return MOVE_DROPS[1]
    return None
_FLEET_ACTIONS = {
    "assign_locomotive",
    "unassign_locomotive",
    "cancel_unassignment",
    "attach_carriage",
    "detach_carriage",
}


class EditConversionError(ValueError):
    """A recorded action has no single-step edit decomposition."""


@dataclass(frozen=True, slots=True)
class Edit:
    """One candidate. Unused fields stay None.

    create: ``station`` then ``other`` as a 2-station line. extend: ``end`` is
    "head" or "tail". insert: ``station`` goes in at ``position`` (1..len-1, or len
    on a loop, meaning between the last and first stations). drop: removes the
    station at ``position``. move_train: train ``train`` of ``line`` (its order in
    that line's ``metro_ids``) drops on hop ``hop`` of ``to_line`` at ``at``.
    """

    kind: str
    line: int | None = None
    station: int | None = None
    other: int | None = None
    position: int | None = None
    end: str | None = None
    offer: int | None = None
    train: int | None = None
    to_line: int | None = None
    hop: int | None = None
    at: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Edit":
        if data.get("kind") not in EDIT_KINDS:
            raise ValueError(
                f"unknown edit kind {data.get('kind')!r}; expected one of {EDIT_KINDS}"
            )
        return cls(**data)


WAIT = Edit("wait")


def routes(state: Dict[str, Any]) -> List[Tuple[List[int], bool]]:
    """Each line's station indices in order, with its loop flag."""

    index = state["index"]["station_id_to_index"]
    return [
        ([index[sid] for sid in path["station_ids"]], bool(path["is_looped"]))
        for path in state["paths"]
    ]


def apply_route_edit(
    route: Sequence[int], loop: bool, edit: Edit
) -> Tuple[List[int], bool]:
    """The route and loop flag after a route edit (no game rules beyond shape)."""

    new = list(route)
    if edit.kind == "extend":
        if loop:
            raise EditConversionError("a looped line has no ends to extend")
        new.insert(0 if edit.end == "head" else len(new), edit.station)
    elif edit.kind == "insert":
        new.insert(edit.position, edit.station)
    elif edit.kind == "drop":
        del new[edit.position]
    elif edit.kind == "close_loop":
        loop = True
    elif edit.kind == "open_loop":
        loop = False
    else:
        raise ValueError(f"{edit.kind!r} is not a route edit; use one of {ROUTE_KINDS}")
    return new, loop


def edit_action(edit: Edit, state: Dict[str, Any]) -> Dict[str, Any]:
    """The ``MiniMetroEnv`` action that performs ``edit`` in ``state``."""

    if edit.kind == "create":
        return {
            "type": "create_path",
            "stations": [edit.station, edit.other],
            "loop": False,
        }
    if edit.kind in ROUTE_KINDS:
        route, loop = routes(state)[edit.line]
        new, new_loop = apply_route_edit(route, loop, edit)
        return {
            "type": "replace_path",
            "path_index": edit.line,
            "stations": new,
            "loop": new_loop,
        }
    if edit.kind == "remove_line":
        return {"type": "remove_path", "path_index": edit.line}
    if edit.kind in _FLEET_ACTIONS:
        return {"type": edit.kind, "path_index": edit.line}
    if edit.kind == "choose_offer":
        return {"type": "choose_offer", "offer_index": edit.offer}
    if edit.kind == "place_interchange":
        return {"type": "place_interchange", "station_index": edit.station}
    if edit.kind == "wait":
        return {"type": "noop"}
    if edit.kind == "move_train":
        return {
            "type": "move_locomotive",
            "path_index": edit.line,
            "train_index": edit.train,
            "to_path_index": edit.to_line,
            "to_hop_index": edit.hop,
            "at": edit.at,
        }
    raise ValueError(f"unknown edit kind {edit.kind!r}; expected one of {EDIT_KINDS}")


def enumerate_edits(state: Dict[str, Any]) -> List[Edit]:
    """Every structurally valid edit in ``state``, in a fixed deterministic order;
    ``wait`` (do nothing now) is always listed last."""

    limits = state.get("line_limits")
    if limits is None:
        raise ValueError(
            "state has no 'line_limits' block, so free line slots are unknown; "
            "use a structured state from the current MiniMetroEnv (re-export older "
            "datasets through the edit converter)"
        )
    stations = len(state["stations"])
    lines = routes(state)
    edits: List[Edit] = []
    if len(lines) < limits["unlocked"]:
        edits += [
            Edit("create", station=a, other=b)
            for a in range(stations)
            for b in range(stations)
            if a != b
        ]
    for line, (route, loop) in enumerate(lines):
        absent = [s for s in range(stations) if s not in route]
        if not loop:
            edits += [
                Edit("extend", line=line, station=s, end=end)
                for end in ("head", "tail")
                for s in absent
            ]
        last = len(route) if loop else len(route) - 1
        edits += [
            Edit("insert", line=line, station=s, position=p)
            for p in range(1, last + 1)
            for s in absent
        ]
        if len(route) > 2:  # the env accepts 2-station loops
            edits += [Edit("drop", line=line, position=p) for p in range(len(route))]
        edits.append(Edit("open_loop" if loop else "close_loop", line=line))
        edits.append(Edit("remove_line", line=line))
        edits += [Edit(kind, line=line) for kind in _fleet_kinds(state, line, limits)]
    edits += _train_moves(state, lines, limits)
    weekly = state.get("weekly") or {}
    if weekly.get("pending"):
        edits += [Edit("choose_offer", offer=o["index"]) for o in weekly["offers"]]
    if (weekly.get("interchange") or {}).get("inventory", 0) > 0:
        edits += [
            Edit("place_interchange", station=s)
            for s, station in enumerate(state["stations"])
            if not station.get("is_interchange")
        ]
    edits.append(WAIT)
    return edits


def _fleet_kinds(state: Dict[str, Any], line: int, limits: Dict[str, Any]) -> List[str]:
    path_id = state["paths"][line]["id"]
    trains = [m for m in state["metros"] if m["path_id"] == path_id]
    leaving = [m for m in trains if m["unassignment_queued"]]
    staying = [m for m in trains if not m["unassignment_queued"]]
    fleet = state["fleet"]
    per_line = limits.get("locomotives_per_line")
    # Under drop points nothing goes back to the toolbar, so the game always refuses
    # unassign_locomotive, cancel_unassignment and detach_carriage (drop_points.REFUSED).
    to_toolbar = "metro_ids" not in state["paths"][line]
    kinds = []
    if fleet["locomotives_available"] > 0 and (
        per_line is None or len(trains) < per_line
    ):
        kinds.append("assign_locomotive")
    if staying and to_toolbar:
        kinds.append("unassign_locomotive")
    if leaving and to_toolbar:
        kinds.append("cancel_unassignment")
    if fleet["carriages_available"] > 0 and staying:
        kinds.append("attach_carriage")
    if to_toolbar and any(m["carriage_ids"] for m in trains):
        kinds.append("detach_carriage")
    return kinds


def line_trains(state: Dict[str, Any], line: int) -> List[Dict[str, Any]] | None:
    """``line``'s trains in ``train_index`` order, or None when the state has no
    ``metro_ids`` (rules without drop points, or a dataset exported before them)."""

    ids = state["paths"][line].get("metro_ids")
    if ids is None:
        return None
    by_id = {metro["id"]: metro for metro in state["metros"]}
    return [by_id[metro_id] for metro_id in ids]


def hop_count(route: Sequence[int], loop: bool) -> int:
    return len(route) if loop else len(route) - 1


def _train_moves(state, lines, limits) -> List[Edit]:
    trains = [line_trains(state, line) for line in range(len(lines))]
    if any(t is None for t in trains):
        return []
    per_line = limits.get("locomotives_per_line")
    edits = []
    for line, line_metros in enumerate(trains):
        for k, metro in enumerate(line_metros):
            if metro["unassignment_queued"]:  # leaving, or already being moved
                continue
            for to_line, (route, loop) in enumerate(lines):
                if to_line != line and per_line is not None:
                    if len(trains[to_line]) >= per_line:
                        continue
                edits += [
                    Edit(
                        "move_train", line=line, train=k, to_line=to_line, hop=h, at=at
                    )
                    for h in range(hop_count(route, loop))
                    for at in MOVE_DROPS
                ]
    return edits


def route_edits(
    line: int, old: Sequence[int], old_loop: bool, new: Sequence[int], new_loop: bool
) -> List[Edit]:
    """Edits turning ``old`` into ``new``: keep the longest in-order common run,
    insert missing stations next to kept neighbours, drop the rest, then fix the
    loop flag. A redraw with nothing in common first extends to ``new[0]``."""

    if old_loop and new_loop and new and new[0] not in old[:1]:
        common = [s for s in old if s in new]
        if common:  # align the cycle to start where the old loop starts
            k = list(new).index(common[0])
            new = list(new[k:]) + list(new[:k])
    current, loop, edits = list(old), old_loop, []

    def do(edit: Edit) -> None:
        nonlocal current, loop
        edits.append(edit)
        current, loop = apply_route_edit(current, loop, edit)

    if loop and not new_loop:
        do(Edit("open_loop", line=line))
    keep = set(_lcs(current, new))
    for station in [s for s in current if s in new and s not in keep]:
        if len(current) <= 2:
            raise EditConversionError(
                f"line {line} redraw {list(old)} -> {list(new)} reorders a "
                "2-station line; no single-station edit sequence keeps it valid"
            )
        do(Edit("drop", line=line, position=current.index(station)))
    if not keep:  # a full redraw: grow the new route from one end, drop the old
        if loop:
            do(Edit("insert", line=line, station=new[0], position=len(current)))
        else:
            do(Edit("extend", line=line, station=new[0], end="tail"))
        keep = {new[0]}
    anchor = next(k for k, s in enumerate(new) if s in keep)
    for k in range(anchor + 1, len(new)):
        if new[k] in keep:
            continue
        p = current.index(new[k - 1])
        if p == len(current) - 1 and not loop:
            do(Edit("extend", line=line, station=new[k], end="tail"))
        else:
            do(Edit("insert", line=line, station=new[k], position=p + 1))
    for k in range(anchor - 1, -1, -1):
        p = current.index(new[k + 1])
        if p == 0 and not loop:
            do(Edit("extend", line=line, station=new[k], end="head"))
        elif p == 0:
            do(Edit("insert", line=line, station=new[k], position=len(current)))
        else:
            do(Edit("insert", line=line, station=new[k], position=p))
    for station in [s for s in current if s not in new]:
        do(Edit("drop", line=line, position=current.index(station)))
    if new_loop and not loop:
        do(Edit("close_loop", line=line))
    if current != list(new) or loop != new_loop:
        raise EditConversionError(
            f"line {line} edits reached {current} (loop={loop}), not {list(new)} "
            f"(loop={new_loop})"
        )
    return edits


def decompose_action(
    action: Dict[str, Any], before: Dict[str, Any], after: Dict[str, Any]
) -> List[Edit]:
    """Edits reproducing an accepted ``action``; ``before``/``after`` are the
    structured states around it, so routes come from what the game committed."""

    kind = action.get("type")
    if kind == "create_path":
        known = {path["id"] for path in before["paths"]}
        added = [i for i, p in enumerate(after["paths"]) if p["id"] not in known]
        if len(added) != 1:
            raise EditConversionError(
                f"create_path added {len(added)} lines; expected exactly one"
            )
        line = added[0]
        route, loop = routes(after)[line]
        first = Edit("create", station=route[0], other=route[1])
        return [first, *route_edits(line, route[:2], False, route, loop)]
    if kind == "replace_path":
        line = action["path_index"]
        old, old_loop = routes(before)[line]
        new, new_loop = routes(after)[line]
        if (old, old_loop) == (new, new_loop):
            raise EditConversionError(
                f"replace_path left line {line} unchanged; nothing to label"
            )
        return route_edits(line, old, old_loop, new, new_loop)
    if kind == "remove_path":
        return [Edit("remove_line", line=action["path_index"])]
    if kind in _FLEET_ACTIONS:
        return [Edit(kind, line=action["path_index"])]
    if kind == "choose_offer":
        return [Edit("choose_offer", offer=action["offer_index"])]
    if kind == "place_interchange":
        return [Edit("place_interchange", station=action["station_index"])]
    if kind == "move_locomotive" and "at" in action:
        at = snapped_drop(action["at"])
        if at is None:
            raise EditConversionError(
                f"move_locomotive drop at {action['at']} is not one of {MOVE_DROPS} "
                f"or within {MOVE_DROP_SNAP} of a hop end"
            )
        return [
            Edit(
                "move_train",
                line=action["path_index"],
                train=action["train_index"],
                to_line=action["to_path_index"],
                hop=action["to_hop_index"],
                at=at,
            )
        ]
    raise EditConversionError(
        f"action type {kind!r} has no edit form; edits cover create_path, "
        "replace_path, remove_path, fleet changes, move_locomotive drops at "
        f"{MOVE_DROPS}, choose_offer and place_interchange"
    )


def _lcs(a: Sequence[int], b: Sequence[int]) -> List[int]:
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            table[i][j] = (
                table[i + 1][j + 1] + 1
                if a[i] == b[j]
                else max(table[i + 1][j], table[i][j + 1])
            )
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return out
