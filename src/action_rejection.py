"""Explain why the game rejected a programmatic action.

``Mediator.apply_action`` keeps its plain ``bool`` contract, and a rejected action
never mutates game state, so the reason is derived afterwards from the unchanged
state by re-checking the same preconditions in the same order, reusing the game's
own helpers (route normalization, tunnel budget, candidate geometry, train
rebinding). Each reason says what was wrong, which input caused it, and what would
be accepted. When no player-meaningful cause can be pinpointed the reason says
so explicitly instead of guessing.
"""

from __future__ import annotations

from typing import Any

import carriage_moves
import drop_points
import train_relocation
from action_rejection_weekly import explain_choose_offer, explain_place_interchange
from config import path_order_shift, path_width
from crossings import within_tunnel_budget
from entity.path import Path
from path_lifecycle import repeats_a_station
from path_replacement import _choose_binding, _normalize, _target_motion
from path_replacement_geometry import build_candidate

_FLEET_TYPES = (
    "assign_locomotive",
    "unassign_locomotive",
    "cancel_unassignment",
    "attach_carriage",
    "detach_carriage",
)
_KNOWN_TYPES = (
    "create_path",
    "replace_path",
    "remove_path",
    "buy_line",
    *_FLEET_TYPES,
    "choose_offer",
    "place_interchange",
    "move_locomotive",
    "move_carriage",
    "pause",
    "resume",
    "noop",
)


def _line_names(host: Any) -> str:
    count = len(host.paths)
    return "there are no lines yet" if count == 0 else f"lines are L0..L{count - 1}"


def _station_range(host: Any) -> str:
    return f"stations are S0..S{len(host.stations) - 1}"


def _station_index_problem(host: Any, stations: Any) -> str | None:
    if type(stations) is not list:
        return f"'stations' must be a list of station indices, got {stations!r}"
    if len(stations) < 2:
        return f"a line needs at least 2 stations, got {stations!r}"
    for value in stations:
        if type(value) is not int or not 0 <= value < len(host.stations):
            return f"station index {value!r} does not exist; {_station_range(host)}"
    return None


def _select_path(host: Any, action: dict) -> tuple[Any | None, str | None, str]:
    """Return (path, problem, label) for a path_index/path_id selector."""

    has_id, has_index = "path_id" in action, "path_index" in action
    if has_id == has_index:
        return None, "give exactly one of 'path_index' or 'path_id'", "line"
    if has_index:
        index = action["path_index"]
        if type(index) is not int or not 0 <= index < len(host.paths):
            return (
                None,
                f"line index {index!r} does not exist; {_line_names(host)}",
                "line",
            )
        return host.paths[index], None, f"L{index}"
    path_id = action["path_id"]
    for index, path in enumerate(host.paths):
        if path.id == path_id:
            return path, None, f"L{index}"
    return None, f"no line has id {path_id!r}; {_line_names(host)}", "line"


def _drafted_route(stations: list[int], loop: bool) -> tuple[list[int] | None, bool]:
    """The route ``create_path`` actually commits, replaying PathLifecycle's
    drafting rules (``add_station_to_path`` / ``end_path_on_station``) on indices:
    an immediate repeat is skipped, revisiting the first station closes a loop, and
    any other station is appended even if visited before. None when the draft
    aborts because it never leaves its first station."""

    draft, looped = [stations[0]], False
    to_add = stations[1:-1]
    if loop:
        to_add = stations[1:-1] if stations[-1] == stations[0] else stations[1:]
    for index in to_add:
        if draft[-1] == index:
            continue
        if len(draft) > 1 and draft[0] == index:
            looped = True
        elif draft[0] != index:
            looped = False
            draft.append(index)
    end = stations[0] if loop else stations[-1]
    if len(draft) > 1 and draft[-1] == end:
        return draft, looped
    if len(draft) > 1 and draft[0] == end:
        return draft, True
    if draft[0] != end:
        return [*draft, end], looped
    return None, looped


def _explain_create(host: Any, action: dict) -> str:
    stations, loop = action.get("stations", []), action.get("loop", False)
    if type(loop) is not bool:
        return f"'loop' must be true or false, got {loop!r}"
    problem = _station_index_problem(host, stations)
    if problem:
        return problem
    if len(host.paths) >= host.unlocked_num_paths:
        return (
            f"no free line slot: {len(host.paths)} of {host.unlocked_num_paths} unlocked "
            f"lines are in use; {_line_source_hint(host)}, remove one, or extend an "
            "existing line with replace_path"
        )
    if repeats_a_station(stations):
        return (
            f"route {stations} repeats a station; each station may appear once "
            "(a loop may end on its first station)"
        )
    route, route_loop = _drafted_route(stations, loop)
    if route is None:
        return (
            f"route {stations} collapses to the single station S{stations[0]}; "
            "a line needs 2 different stations"
        )
    if not within_tunnel_budget(host, [host.stations[i] for i in route], route_loop):
        return (
            f"route {stations} (drawn as {route}{' loop' if route_loop else ''}) "
            f"crosses water more times than the {host.available_tunnels} tunnel(s) "
            "left allow; route around the water or free a tunnel by rerouting "
            "another line"
        )
    return _unpinpointed("create_path")


def _explain_replace(host: Any, action: dict) -> str:
    path, problem, label = _select_path(host, action)
    stations, loop = action.get("stations"), action.get("loop", False)
    problem = problem or _station_index_problem(host, stations)
    if problem:
        return problem
    if type(loop) is not bool:
        return f"'loop' must be true or false, got {loop!r}"
    route = _normalize(host, stations, loop)
    if route is None:
        return (
            f"route {stations} repeats a station; each station may appear once "
            "(a loop may end on its first station)"
        )
    index_of = {id(station): i for i, station in enumerate(host.stations)}
    kept = {id(station) for station in route}
    for metro in path.metros:
        for passenger in metro.passengers:
            plan = host.travel_plans.get(passenger)
            next_station = getattr(plan, "next_station", None)
            if next_station is not None and id(next_station) not in kept:
                stop = index_of.get(id(next_station))
                return (
                    f"a passenger riding {label} is heading to S{stop}, which route "
                    f"{stations} drops; keep S{stop} on {label} until they arrive"
                )
    if not within_tunnel_budget(host, route, loop, exclude=path):
        return (
            f"route {stations} for {label} crosses water more times than the "
            "tunnel budget allows; route around the water or free a tunnel"
        )
    motions = [_target_motion(path, metro) for metro in path.metros]
    if any(motion is None for motion in motions):
        return _unpinpointed("replace_path", f"a train on {label} is mid-manoeuvre")
    candidate = build_candidate(
        path,
        route,
        loop,
        Path,
        tuple(host.paths),
        path_order_shift,
        path_width,
        set(),
        set(),
    )
    for motion in motions:
        if _choose_binding(candidate, motion) is None:
            return (
                f"a train on {label} is {_where(motion, index_of)}, a stretch route "
                f"{stations} removes or reverses; keep that stretch (e.g. add new "
                "stations at either end) or retry once the train has moved on"
            )
    return _unpinpointed("replace_path")


def _where(motion: Any, index_of: dict[int, int]) -> str:
    """Describe the stretch a train is bound to, from the same key the game
    matches against: ("path", from, to, ...) or ("padding", a, b, c, ...)."""

    names = [f"S{index_of[k]}" for k in motion.key[1:4] if k in index_of]
    if motion.key[0] == "padding" and len(names) == 3:
        return f"passing through {names[1]} ({names[0]}->{names[1]}->{names[2]})"
    if len(names) >= 2 and motion.stopped:
        return f"stopped at {names[1]} after arriving from {names[0]}"
    if len(names) >= 2:
        return f"travelling from {names[0]} to {names[1]}"
    return "on a stretch that could not be named"


def _has_currency(host: Any) -> bool:
    return getattr(getattr(host, "ruleset", None), "currency", True)


def _line_source_hint(host: Any) -> str:
    if _has_currency(host):
        return "buy a line (buy_line)"
    return (
        "wait for a weekly New Line offer (lines cannot be bought under this "
        f"ruleset; {host.unlocked_num_paths} of {host.num_paths} are unlocked)"
    )


def _explain_buy(host: Any, action: dict) -> str:
    if not _has_currency(host):
        if host.unlocked_num_paths >= host.num_paths:
            return (
                f"buy_line is not available under the {host.ruleset.name} rules (no "
                f"currency), and all {host.num_paths} lines are already unlocked"
            )
        return (
            f"buy_line is not available under the {host.ruleset.name} rules: there is "
            "no currency, so lines come only from the weekly New Line offers (take "
            "one with choose_offer when a week ends and offers are pending), never "
            f"from a purchase; {host.unlocked_num_paths} of {host.num_paths} lines "
            "are unlocked. Waiting does not unlock a line by itself"
        )
    slot = action.get("path_index")
    if slot is not None and type(slot) is not int:
        return f"'path_index' must be an integer line slot, got {slot!r}"
    next_slot = host.get_next_path_button_idx_to_purchase()
    if next_slot is None:
        return "every line slot is already bought"
    if slot is None:
        slot = next_slot
    if not 0 <= slot < len(host.path_buttons):
        return f"line slot {slot} does not exist; slots are 0..{len(host.path_buttons) - 1}"
    if slot != next_slot:
        return f"line slots are bought in order; the next one is path_index {next_slot}"
    price = host.get_purchase_price_for_path_button_idx(slot)
    if price is not None and host.line_credits < price:
        return (
            f"line slot {slot} costs {price} line credits and you have "
            f"{host.line_credits}; deliver more passengers first"
        )
    return _unpinpointed("buy_line")


def _explain_fleet(host: Any, action: dict, action_type: str) -> str:
    path, problem, label = _select_path(host, action)
    if problem:
        return problem
    trains = len(path.metros)
    if action_type == "assign_locomotive":
        limit = getattr(
            getattr(host, "ruleset", None), "max_locomotives_per_line", None
        )
        if limit is not None and trains >= limit:
            return f"{label} already has {trains} locomotives (limit {limit}); assign to another line or return one first"
        if host.available_locomotives <= 0:
            return (
                f"no spare locomotive: all {host.num_metros} are on lines; "
                "unassign one from another line first"
            )
    elif action_type == "unassign_locomotive":
        if trains == 0:
            return f"{label} has no locomotive to unassign"
        if all(m.is_unassignment_queued for m in path.metros):
            return f"every locomotive on {label} is already queued to leave"
    elif action_type == "cancel_unassignment":
        if not any(m.is_unassignment_queued for m in path.metros):
            return f"no locomotive on {label} is queued to leave"
    elif action_type == "attach_carriage":
        if host.available_carriages <= 0:
            return (
                f"no spare carriage: all {host.num_carriages} are attached; "
                "detach one from another line first"
            )
        if trains == 0:
            return (
                f"{label} has no locomotive to attach a carriage to; assign one first"
            )
        if all(m.is_unassignment_queued for m in path.metros):
            return (
                f"every locomotive on {label} is queued to leave, and queued "
                "locomotives can't take carriages; assign another locomotive to "
                f"{label} (or cancel the unassignment) first"
            )
    elif action_type == "detach_carriage":
        if not any(m.carriages for m in path.metros):
            return f"no locomotive on {label} has a carriage attached"
        return (
            f"no carriage on {label} can be detached now: every rider must still fit "
            "afterwards and locomotives queued to leave can't change carriages; "
            "retry when the train has unloaded"
        )
    problem = _line_state_problem(host, path, label, "take fleet changes")
    return problem or _unpinpointed(action_type)


def _line_state_problem(host: Any, path: Any, label: str, verb: str) -> str | None:
    """Why the game treats ``path`` as not a complete line, if it does."""

    from fleet_management import _path_is_complete

    if getattr(path, "is_being_created", False) or getattr(path, "temp_point", None):
        return (
            f"{label} is being edited (a redraw or extension is in progress) and "
            f"can't {verb} until that edit finishes"
        )
    index_of = {id(station): i for i, station in enumerate(host.stations)}
    seen: set[int] = set()
    for station in path.stations:
        if id(station) in seen:
            stops = [index_of.get(id(s)) for s in path.stations]
            return (
                f"{label} visits S{index_of.get(id(station))} more than once "
                f"(stations {stops}), which the game treats as an incomplete line "
                f"that can't {verb}; redraw it without repeats using replace_path"
            )
        seen.add(id(station))
    if not _path_is_complete(host, path):
        return f"{label} is not a complete line, so it can't {verb}"
    return None


def _explain_remove(host: Any, path: Any, label: str) -> str:
    from fleet_management import _queue_state_is_canonical

    problem = _line_state_problem(host, path, label, "be removed")
    if problem:
        return problem
    # Same gate as PathLifecycle.remove_path, which tolerates the stale
    # service-cache window.
    if not _queue_state_is_canonical(host, allow_stale_bound=True):
        return (
            "the train fleet is mid-change (a locomotive or carriage move has not "
            f"settled), so {label} can't be removed yet; retry after a short wait"
        )
    return (
        f"removing {label} failed partway and was rolled back, leaving the game "
        "exactly as before; retry after a short wait"
    )


def _unpinpointed(action_type: str, hint: str = "") -> str:
    detail = f" ({hint})" if hint else ""
    return (
        f"{action_type} was rejected by an internal consistency check{detail} that "
        "no input change can fix directly; retry after a short wait"
    )


def explain_rejection(host: Any, action: object) -> str:
    """The reason ``host.apply_action(action)`` returned False.

    Call only right after a rejection: it reads the (unchanged) current state.
    Never raises: the game has already rejected the action cleanly, so a failure
    while explaining must not turn that rejection into a crash.
    """

    try:
        return _explain(host, action)
    except Exception as error:  # noqa: BLE001 - explaining must never crash a step
        action_type = action.get("type") if isinstance(action, dict) else None
        return (
            f"{action_type} was rejected, but the reason could not be determined "
            f"(explainer error: {type(error).__name__}: {error}); check the action's "
            "indices and the current resources before retrying"
        )


def _explain(host: Any, action: object) -> str:
    if getattr(host, "is_game_over", False):
        return "the game is over; no further actions are accepted"
    if not isinstance(action, dict):
        return f"an action must be a JSON object, got {type(action).__name__}"
    action_type = action.get("type")
    if action_type not in _KNOWN_TYPES:
        return f"unknown action type {action_type!r}; known types: {', '.join(_KNOWN_TYPES)}"
    if drop_points.enabled(host):
        if action_type == drop_points.MOVE_TRAIN:
            return drop_points.train_problem(host, action) or _unpinpointed(action_type)
        if action_type == drop_points.MOVE_CARRIAGE:
            return drop_points.carriage_problem(host, action) or _unpinpointed(
                action_type
            )
        if action_type in drop_points.REFUSED:
            return (
                f"{action_type} is not part of rules preset {host.ruleset.name!r}: "
                f"{drop_points.REFUSED[action_type]}; move trains and carriages "
                "between lines with move_locomotive and move_carriage instead"
            )
        if action_type in ("assign_locomotive", "attach_carriage"):
            problem = drop_points.toolbar_problem(host, action)
            if problem:
                return problem
    if action_type == train_relocation.ACTION:
        return train_relocation.problem(host, action) or _unpinpointed(action_type)
    if action_type == carriage_moves.ACTION:
        return carriage_moves.problem(host, action) or _unpinpointed(action_type)
    if action_type in _FLEET_TYPES:
        return _explain_fleet(host, action, action_type)
    if action_type == "create_path":
        return _explain_create(host, action)
    if action_type == "replace_path":
        return _explain_replace(host, action)
    if action_type == "buy_line":
        return _explain_buy(host, action)
    if action_type == "choose_offer":
        return explain_choose_offer(host, action)
    if action_type == "place_interchange":
        return explain_place_interchange(host, action)
    if action_type == "remove_path":
        if "path_id" not in action and "path_index" not in action:
            return "remove_path needs 'path_index' or 'path_id'"
        # The game uses path_id when both selectors are given.
        key = "path_id" if "path_id" in action else "path_index"
        selector = {key: action[key]}
        path, problem, label = _select_path(host, selector)
        return problem or f"remove_path refused: {_explain_remove(host, path, label)}"
    return _unpinpointed(action_type)
