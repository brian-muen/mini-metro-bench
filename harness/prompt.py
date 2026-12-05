"""System prompt, per-turn state text, and reply parsing for the VLM harness."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from config import (
    interchange_boarding_speed_multiplier,
    interchange_overcrowding_threshold,
    station_overcrowding_limit_ms,
    station_overcrowding_threshold,
)
from recursive_contract import validate_replay_action

MAX_ACTIONS_PER_TURN = 8
ALLOWED_ACTION_TYPES = (
    "create_path",
    "replace_path",
    "remove_path",
    "assign_locomotive",
    "unassign_locomotive",
    "attach_carriage",
    "detach_carriage",
    "buy_line",
    "choose_offer",
    "place_interchange",
    "move_locomotive",
    "move_carriage",
    "noop",
)
# Weekly-upgrade actions: exact key set, the one index each requires.
_WEEKLY_ACTION_INDEX_KEYS = {
    "choose_offer": "offer_index",
    "place_interchange": "station_index",
}

_PROMPT_TEMPLATE = f"""You are playing Mini Metro. Your goal is to deliver as many passengers as possible before the game ends.

Rules:
- Stations have a shape. Passengers appear at stations and want to travel to ANY station of their destination shape (drawn as a small shape next to the station). They can transfer between lines at shared stations.
- A station with more than {station_overcrowding_threshold} waiting passengers is overcrowded and its timer runs; once it has {station_overcrowding_threshold} or fewer, the timer runs back down. (An Interchange station, below, tolerates {interchange_overcrowding_threshold}.) The game ends the moment any station's timer reaches {{limit_s}} s. Passengers riding a train never count.
{{economy}}- A line does nothing until you assign a locomotive to it. Carriages add capacity to a line's train.
- On maps with water, each line crossing the water uses a tunnel from a limited pool.
{{weekly}} goes into an inventory until you place it on a station with place_interchange. An Interchange station holds {interchange_overcrowding_threshold} waiting passengers before it counts as overcrowded and loads and unloads trains {interchange_boarding_speed_multiplier}x faster.
- The game is paused while you think. After your reply the simulation runs for a few seconds of game time, then you are asked again (sooner if a new station appears).
{{strategy}}
{{view}}

Actions (JSON objects):
- {{"type": "create_path", "stations": [0, 3, 1], "loop": false}}  build a new line through stations in order (needs a free unlocked line slot)
- {{"type": "replace_path", "path_index": 0, "stations": [0, 3, 1, 2], "loop": true}}  redraw an existing line (keeps its trains)
- {{"type": "remove_path", "path_index": 0}}
- {{"type": "assign_locomotive", "path_index": 0}} / {{"type": "unassign_locomotive", "path_index": 0}}
- {{"type": "attach_carriage", "path_index": 0}} / {{"type": "detach_carriage", "path_index": 0}}
{{buy_line}}- {{"type": "choose_offer", "offer_index": 0}}  take one of the pending weekly offers (only while the state text says an offer is pending)
- {{"type": "place_interchange", "station_index": 2}}  turn station S2 into an Interchange (needs one in your inventory)
- {{"type": "noop"}}

Reply with ONE JSON object and nothing else:
{{"plan": "<one or two sentences: your current strategy, shown back to you next turn>", "actions": [<up to {MAX_ACTIONS_PER_TURN} actions, applied in order; [] to just let time run>]}}"""

# Per-preset briefing: what the economy and the weekly calendar are under each
# rules preset. mm-current-1 reproduces the published SYSTEM_PROMPT exactly.
_PRESET_BRIEFINGS = {
    "mm-current-1": {
        "economy": "- Each delivery gives 1 line credit. New stations appear as total deliveries grow (4th at 10, 5th at 40, 6th at 90, ...).\n- You start with 1 line slot. Buying more costs line credits (2nd line 90, 3rd 210, 4th 350).\n",
        "weekly": "- Every week of game time the simulation FREEZES and offers you a choice of upgrades (the state text lists them); time does not advance until you pick one with choose_offer. +1 Locomotive / +1 Carriage / +1 Tunnel add to your resources, New Line unlocks the next line slot for free, and an Interchange",
        "buy_line": '- {"type": "buy_line", "path_index": 1}  buy the next locked line slot (path_index is the slot number)\n',
        "strategy": "",
    },
    "mm-current-2": {
        "economy": (
            "- There is no currency: score is passengers delivered. New stations appear "
            "as total deliveries grow (4th at 10, 5th at 40, 6th at 90, ...).\n"
            "- You start with 3 lines (up to 7 in total) and 3 locomotives; on maps "
            "with water you start with 3 tunnels. More lines come only from the weekly "
            "New Line offer.\n"
        ),
        "weekly": (
            "- Every week of game time you get +1 locomotive automatically, then the "
            "simulation FREEZES and offers you two upgrades (the state text lists "
            "them); time does not advance until you pick one with choose_offer. New "
            "Line unlocks another line (up to 7), +1 Carriage adds to your carriages, "
            "+2 Tunnels (maps with water) adds two tunnels, and an Interchange"
        ),
        "buy_line": "",
    },
    "mm-current-3": {
        "limit_s": "45",
        "economy_by_deliveries": (
            "- There is no currency: score is passengers delivered. New stations appear "
            "as total deliveries grow (4th at 10, 5th at 40, 6th at 90, ...).\n"
            "- You start with 3 lines (up to 7 in total) and 3 locomotives; on maps "
            "with water you start with 3 tunnels. More lines come only from the weekly "
            "New Line offer.\n"
        ),
        "economy": (
            "- There is no currency: score is passengers delivered. New stations "
            "appear over time whatever you deliver: one game day lasts 20 s, about 5 "
            "new stations open in the first week, then roughly one every day and a "
            "half, until the map's 20-station cap (around day 25). One of the three "
            "opening stations is a square; after that circles are the most common "
            "shape, then triangles, with only the odd square and one-off special "
            "shapes later.\n"
            "- You start with 3 lines (up to 7 in total) and 3 locomotives; on maps "
            "with water you start with 3 tunnels. More lines come only from the weekly "
            "New Line offer.\n"
        ),
        "weekly": (
            "- Every week (7 game days, 140 s of game time) you get +1 locomotive "
            "automatically, then the simulation FREEZES and offers you two upgrades "
            "(the state text lists them); time does not advance until you pick one "
            "with choose_offer. New Line unlocks another line (up to 7), +1 Carriage "
            "adds to your carriages, +2 Tunnels (maps with water) adds two tunnels, "
            "and from the start of week 3 (the second boundary; at most twice a game) "
            "an Interchange"
        ),
        "buy_line": "",
    },
}
# Strategy for the presets that start with 3 lines and grow by the weekly calendar.
# Pilot games kept every station on one line and left the other lines and spare
# locomotives idle, so the guidance leads with using all of them.
_STRATEGY = (
    "\nStrategy:\n"
    "- Opening: run every line you have, one locomotive each. With 3 lines and 3 "
    "locomotives, build 3 lines and put one locomotive on each before you put a "
    "second locomotive on any line. A second train on a line never beats a line "
    "that is not built.\n"
    "- Keep every station on a line. Connect a new station within a turn or two: an "
    "unconnected station fills up and its overcrowding timer is what ends the game.\n"
    "- Give each line a mix of shapes and let lines share stations, so every "
    "passenger can reach its shape directly or with one transfer. Rare shapes "
    "(squares and the one-off specials) should be reachable from every line.\n"
    "- Several short lines carry more than one long line. A loop suits a ring of busy "
    "stations; split a line that has grown too long.\n"
    "- Rebalance instead of waiting. Locomotives and carriages can move: "
    "unassign_locomotive or detach_carriage on a quiet line (a train with riders "
    "returns once they are off), then assign_locomotive or attach_carriage on the "
    "line whose stations are filling up. Having no spare locomotive is not a reason "
    "to do nothing.\n"
    "- Never just let time run while a station's overcrowding timer is above 0 s: "
    "that turn, add or move a train or carriage to its line, connect it to another "
    "line, or shorten its line.\n"
    "- Weekly picks: a New Line while stations outnumber what your lines cover, "
    "otherwise carriages, and an Interchange once one station keeps overcrowding.\n"
    "- To grow a line, add stations at either end with replace_path. Redrawing the "
    "middle of a line is refused while a train is on the stretch you remove.\n"
)
for _name in ("mm-current-2", "mm-current-3"):
    _PRESET_BRIEFINGS[_name]["strategy"] = _STRATEGY
# mm-current-4 is mm-current-3 with the original's 128-station cap.
_MM3_CAP_TEXT = "until the map's 20-station cap (around day 25)"
assert _MM3_CAP_TEXT in _PRESET_BRIEFINGS["mm-current-3"]["economy"], (
    "the mm-current-3 briefing no longer states its station cap; update mm-current-4's"
)
_PRESET_BRIEFINGS["mm-current-4"] = {
    key: value.replace(
        _MM3_CAP_TEXT,
        "up to 128 stations (the 20th around day 25, the 128th around day 200)",
    )
    for key, value in _PRESET_BRIEFINGS["mm-current-3"].items()
}
# The overcrowding limit each preset's briefing states unless it names its own.
_PRESET_BRIEFINGS["mm-current-5"] = dict(_PRESET_BRIEFINGS["mm-current-4"])
_BASE_PASSENGER_TIMING = (
    "- Passenger base intervals: circle stations 10 s, triangle stations 20 s, "
    "square stations 13.33 s of simulation time. Each station starts with an "
    "immediate attempt. Special stations retain the 10.5-19.5 s interval. "
    "These approximate weekday base averages; original hourly/weekend schedules "
    "and extra demand scaling are not modelled.\n"
)
for _key in ("economy", "economy_by_deliveries"):
    if _key in _PRESET_BRIEFINGS["mm-current-5"]:
        _PRESET_BRIEFINGS["mm-current-5"][_key] += _BASE_PASSENGER_TIMING

_PRESET_BRIEFINGS["mm-current-6"] = dict(_PRESET_BRIEFINGS["mm-current-4"])
_PRESET_BRIEFINGS["mm-current-6"]["economy"] += (
    "- Waterless London approximation: stations expand in fixed world coordinates; "
    "the view zooms out without shortening journeys. Passenger arrivals use "
    "shape-specific hourly weekday/weekend schedules and location/tension scaling. "
    "Square stations originate no scheduled demand on weekends. No immediate "
    "activation passenger; absent destination shapes receive no arrivals. "
    "Audio timing, exact land polygons, planner stall boosts and special exhaustion "
    "remain approximate or unmodelled.\n"
)

_PRESET_BRIEFINGS["mm-current-7"] = dict(_PRESET_BRIEFINGS["mm-current-4"])
_PRESET_BRIEFINGS["mm-current-7"]["economy"] += (
    "- London from the original city data: the Thames runs west to east across "
    "the south of the map. Stations open on the original land spots and never in "
    "the water. Each time a line crosses the river it uses one of your tunnels; you "
    "start with 3, and the weekly +2 Tunnels offer adds more. A line that would need "
    "more tunnels than you have is rejected. Passenger arrivals use shape-specific "
    "hourly weekday/weekend schedules and location/tension scaling; square stations "
    "originate no scheduled demand on weekends. Exact station placement, planner "
    "stall boosts and special exhaustion remain approximate.\n"
    '- You can drag a running train to any line: {"type": "move_locomotive", '
    '"path_index": 0, "train_index": 1, "to_path_index": 2, "to_station_index": 5} '
    "moves train 1 of L0 to station S5 on L2 (the same line is allowed). It drops "
    "every rider at its next station and then reappears on L2 just short of S5, from "
    "rest, keeping its carriages; it drives into S5 and boards there. Add "
    '"direction": "forward" (towards the next station in L2\'s station list) or '
    '"backward" to choose which way it travels through S5. A train stopped at a '
    "station cannot be picked up; the Lines summary says which trains are "
    "running.\n"
    "- Overcrowding works as in the original: the ring fills at 45 s and the game "
    "ends 2 s later; a station's timer pauses while a train is stopped there; once "
    "it is no longer overcrowded the timer counts back down at the same speed; and "
    "after each weekly choice every overcrowded station has at least 5 s left.\n"
    "- Tips from experienced players:\n"
    "  - To rescue a crowded station, move the running train that will reach it "
    "soonest: prefer one close by with few riders, since it drops them all first. "
    "Dropping it right behind another train going the same way makes one wait.\n"
    "  - Avoid three or more stations of the same shape in a row on one line: a full "
    "train passes the later ones by. Break the run with another shape, or share "
    "those stations between lines.\n"
    "  - Keep one line and one train spare once the network is built. When a "
    "station is about to overcrowd and no train is near, create a short line "
    "starting at that station (the new train starts at the first station) to a "
    "nearby station of the shape most of its passengers want, then assign the "
    "train. Once it has boarded and left, you can remove the line: its train "
    "still carries its riders to the next station.\n"
    "  - Two trains on a loop should run in opposite directions, and a loop that "
    "crosses the river uses two tunnels.\n"
    "- Trains as in the original:\n"
    "  - A train always stops at the ends of a line and at a sharp turn (where the "
    "line leaves a station back within 45 degrees of where it came in), even with "
    "no one to serve; elsewhere it stops only when someone boards or gets off. "
    "Prefer gentle turns at stations.\n"
    "  - On a line with two or more trains, a train waits at a station until the "
    "train ahead is at least 0.8 x line length / train count away.\n"
    "  - Removing a line frees its slot at once, but each running train carries "
    "its riders to its next station, lets everyone off there, and only then "
    "returns its locomotive and carriages.\n"
    '  - {"type": "move_carriage", "path_index": 0, "train_index": 0, '
    '"to_path_index": 2, "to_train_index": 1} moves the last carriage of train 0 '
    "of L0 to train 1 of L2. Train 0 stops at its next station, the riders who no "
    "longer fit get off there, and only then does the carriage join train 1.\n"
)

# mm-current-8 changes only the drawn and driven shape of a bend, which the frame shows.
_PRESET_BRIEFINGS["mm-current-8"] = dict(_PRESET_BRIEFINGS["mm-current-7"])

_MOVE_TRAIN_7 = _PRESET_BRIEFINGS["mm-current-7"]["economy"][
    _PRESET_BRIEFINGS["mm-current-7"]["economy"].index(
        "- You can drag a running train"
    ) :
]
_MOVE_TRAIN_7 = _MOVE_TRAIN_7[: _MOVE_TRAIN_7.index("- Overcrowding works")]
_MOVE_CARRIAGE_7 = '  - {"type": "move_carriage"'
_DROP_TRAIN = (
    "- Trains and carriages are dropped on a point of a line, as in the original. "
    "Hop h of a line runs from the h-th to the (h+1)-th station in its Lines list "
    '(on a loop the last hop closes it); "at" is how far along it, 0 to 1. '
    '{"type": "move_locomotive", "path_index": 0, "train_index": 1, '
    '"to_path_index": 2, "to_hop_index": 3, "at": 0.7} picks up train 1 of L0, '
    "even one stopped at a station. It boards no one, lets every rider off at its "
    "next station (at once if it is stopped at one), then appears on hop 3 of L2, "
    "70% of the way along, from rest, heading to the nearer end of the hop (at 0.7 "
    "it heads on to the hop's second station). A drop on the train's own hop or the "
    "next one, in the way it already travels, changes nothing.\n"
    '- assign_locomotive and attach_carriage take the same optional "to_hop_index" '
    'and "at": a new train starts there, and a new carriage joins the train nearest '
    "that point. Nothing goes back to the toolbar: unassign_locomotive, "
    "cancel_unassignment and detach_carriage are refused. Move trains and "
    "carriages between lines instead.\n"
)
_DROP_CARRIAGE = (
    '  - {"type": "move_carriage", "path_index": 0, "train_index": 0, '
    '"to_path_index": 2, "to_hop_index": 1, "at": 0.5} moves the last carriage of '
    "train 0 of L0 to the train on L2 nearest the middle of hop 1. Train 0 stops at "
    "its next station, the riders who no longer fit get off there, and only then does "
    "the carriage join.\n"
)


def _drop_briefing(text: str) -> str:
    text = text.replace(_MOVE_TRAIN_7, _DROP_TRAIN)
    head, _, _ = text.partition(_MOVE_CARRIAGE_7)
    return head + _DROP_CARRIAGE if _MOVE_CARRIAGE_7 in text else text


# mm-current-9 replaces the station drop with the original's drop points.
_PRESET_BRIEFINGS["mm-current-9"] = {
    key: _drop_briefing(value) if key.startswith("economy") else value
    for key, value in _PRESET_BRIEFINGS["mm-current-8"].items()
}
_PRESET_BRIEFINGS["mm-current-9"]["strategy"] = _PRESET_BRIEFINGS["mm-current-9"][
    "strategy"
].replace(
    "unassign_locomotive or detach_carriage on a quiet line (a train with riders "
    "returns once they are off), then assign_locomotive or attach_carriage on the "
    "line whose stations are filling up.",
    "move_locomotive or move_carriage from a quiet line to the line whose stations "
    "are filling up.",
)

# mm-current-10 changes only which leg of a bend comes first, which the frame shows.
_PRESET_BRIEFINGS["mm-current-10"] = dict(_PRESET_BRIEFINGS["mm-current-9"])

# From mm-current-7 trains must stop at every line end, so a loop (no ends) is worth
# more; pilot games almost never built one, so the tip leads with loops.
_SHORT_LINES_TIP = (
    "- Several short lines carry more than one long line. A loop suits a ring of busy "
    "stations; split a line that has grown too long.\n"
)
_LOOP_TIP = (
    "- Prefer loops. A loop has no ends, so its trains never make the forced stop and "
    "turnaround at a line end, and every station on it is served in both directions. "
    'Close a line into a loop ("loop": true) whenever its stations roughly form a '
    "ring, and turn a line whose two ends are near each other into one. Keep loops "
    "compact: a few stations around an area, not the whole map.\n"
)
# These presets stop a train at every sharp turn (Ruleset.sharp_turn_stops).
_NO_DOUBLING_BACK_TIP = (
    "- Never let a line double back on itself. A line that goes out to a station and "
    "turns back the way it came, or curves round so its two tracks at a station leave "
    "within 45 degrees of each other, makes every train stop there even with no one "
    "to serve, and runs the same stretch of track twice. Order a line's stations so it "
    "keeps heading the same general way; to reach a station off to the side, extend "
    "the line from its nearer end or give that station its own line.\n"
)
for _name in ("mm-current-7", "mm-current-8", "mm-current-9", "mm-current-10"):
    _tips = _PRESET_BRIEFINGS[_name]["strategy"]
    if _SHORT_LINES_TIP not in _tips:
        raise ValueError(
            f"{_name} strategy lost its short-lines tip; update the loop tip"
        )
    _PRESET_BRIEFINGS[_name]["strategy"] = (
        _tips.replace(_SHORT_LINES_TIP, _LOOP_TIP) + _NO_DOUBLING_BACK_TIP
    )

# mm-current-11 adds the crossing slowdown and the forced Tunnel offer.
_PRESET_BRIEFINGS["mm-current-11"] = dict(_PRESET_BRIEFINGS["mm-current-10"])
_PRESET_BRIEFINGS["mm-current-11"]["economy"] += (
    "- Where two lines cross away from a station, trains on both slow to 0.4 of "
    "their speed through the crossing, so a busy line that crosses others carries "
    "fewer passengers. When you are low on tunnels, the weekly offers include a "
    "Tunnel more often.\n"
)

# mm-current-12 adds the original's passenger routing.
_PRESET_BRIEFINGS["mm-current-12"] = dict(_PRESET_BRIEFINGS["mm-current-11"])
_PRESET_BRIEFINGS["mm-current-12"]["economy"] += (
    "- Passengers take the fastest route by time: they board a train only if it gets "
    "them to a station of their shape sooner than waiting for another, so on a loop "
    "with trains both ways they ride the short way round, and a full train is skipped. "
    "Changing trains costs them time, so direct lines between busy shapes help.\n"
)
_PRESET_BRIEFINGS["mm-current-12"]["strategy"] = (
    "- You start with three lines and three locomotives. Open with all three lines, "
    "each with its own locomotive, rather than one line through every station: an "
    "unused line and an idle locomotive carry nobody. Extend the three as stations "
    "appear.\n" + _PRESET_BRIEFINGS["mm-current-12"]["strategy"]
)

# mini-metro-env: a new line takes a free locomotive on its own, as in the original.
_PRESET_BRIEFINGS["mini-metro-env"] = dict(_PRESET_BRIEFINGS["mm-current-12"])
_PRESET_BRIEFINGS["mini-metro-env"]["economy"] += (
    "- Creating a line also assigns it a free locomotive automatically, if you have "
    "one. You only assign by hand to add a second train or after unassigning.\n"
)
_OPEN_WITH_THREE = "each with its own locomotive, rather than"
if _OPEN_WITH_THREE not in _PRESET_BRIEFINGS["mini-metro-env"]["strategy"]:
    raise ValueError(
        "mm-current-12 strategy lost its opening tip; update mini-metro-env"
    )
_PRESET_BRIEFINGS["mini-metro-env"]["strategy"] = _PRESET_BRIEFINGS["mini-metro-env"][
    "strategy"
].replace(_OPEN_WITH_THREE, "each getting a locomotive when created, rather than")

_DEFAULT_LIMIT_S = str(station_overcrowding_limit_ms // 1000)

# What describe_state shows, versioned so runs played on different observations are never
# compared as one: 1 = before train positions; 2 = each train's hop, at and next station
# (2026-11-23). Bump it whenever the state text gains or loses information.
OBSERVATION_VERSION = 2


_IMAGE_VIEW = "Each turn you get a screenshot (stations labelled S0, S1, ... in red) and a text summary. Station and line indices in actions are the S/L numbers shown."
_TEXT_VIEW = "Each turn you get the game as text only, with no image: a state summary, then the map (visible area, water outlines, each line's track and bends, tunnels, line crossings, every train). Coordinates are world units, x growing right and y growing down. Station and line indices in actions are the S/L numbers shown."


def system_prompt(
    rules_preset: str, *, timed_stations: bool = True, text_only: bool = False
) -> str:
    """The system prompt briefing the model on ``rules_preset``'s rules.

    ``text_only`` briefs the text player, which gets no screenshot.

    ``timed_stations=False`` is for a game on a map without a station schedule under a
    preset whose own map has one: its stations open by deliveries, so the briefing says
    that instead.
    """

    briefing = _PRESET_BRIEFINGS.get(rules_preset)
    if briefing is None:
        raise ValueError(
            f"no VLM briefing for rules preset {rules_preset!r}; briefed presets: "
            f"{', '.join(_PRESET_BRIEFINGS)} (add one to vlm.prompt._PRESET_BRIEFINGS "
            "when registering a preset)"
        )
    prompt = _PROMPT_TEMPLATE
    briefing = dict(briefing)
    by_deliveries = briefing.pop("economy_by_deliveries", None)
    if not timed_stations and by_deliveries is not None:
        briefing["economy"] = by_deliveries
    view = _TEXT_VIEW if text_only else _IMAGE_VIEW
    for key, value in {"limit_s": _DEFAULT_LIMIT_S, "view": view, **briefing}.items():
        prompt = prompt.replace("{" + key + "}", value)
    return prompt


SYSTEM_PROMPT = system_prompt("mm-current-1")


@dataclass
class Decision:
    actions: list[dict[str, Any]] = field(default_factory=list)
    plan: str = ""
    errors: list[str] = field(default_factory=list)
    # Actions the model sent that were not applied (malformed or over the cap).
    dropped: int = 0


def _shape_name(shape_type: Any) -> str:
    return str(getattr(shape_type, "name", shape_type)).lower()


def _extract_json_object(text: str) -> Any:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found in the reply")
    decoded, _ = json.JSONDecoder().raw_decode(text[start:])
    return decoded


def parse_reply(text: str) -> Decision:
    """Turn a model reply into validated actions, naming every dropped action."""

    decision = Decision()
    try:
        payload = _extract_json_object(text)
    except ValueError as error:
        snippet = text.strip()[:120]
        decision.errors.append(
            f"reply ignored: {error} (expected {{'plan': ..., 'actions': [...]}}; got {snippet!r})"
        )
        return decision
    if not isinstance(payload, dict):
        decision.errors.append(
            f"reply ignored: top-level JSON must be an object, got {type(payload).__name__}"
        )
        return decision
    decision.plan = str(payload.get("plan", ""))[:500]
    actions = payload.get("actions", [])
    if not isinstance(actions, list):
        decision.errors.append(
            f"'actions' must be a list of action objects, got {type(actions).__name__}"
        )
        return decision
    if len(actions) > MAX_ACTIONS_PER_TURN:
        decision.errors.append(
            f"{len(actions)} actions sent; only the first {MAX_ACTIONS_PER_TURN} were used"
        )
        decision.dropped += len(actions) - MAX_ACTIONS_PER_TURN
        actions = actions[:MAX_ACTIONS_PER_TURN]
    for index, action in enumerate(actions):
        label = f"actions[{index}]"
        action_type = action.get("type") if isinstance(action, dict) else None
        if action_type not in ALLOWED_ACTION_TYPES:
            decision.errors.append(
                f"{label} dropped: unknown type {action_type!r}; "
                f"allowed types are {', '.join(ALLOWED_ACTION_TYPES)}"
            )
            decision.dropped += 1
            continue
        index_key = _WEEKLY_ACTION_INDEX_KEYS.get(action_type)
        if index_key is not None:
            problem = _weekly_action_problem(action, index_key)
            if problem:
                decision.errors.append(f"{label} dropped: {problem}")
                decision.dropped += 1
            else:
                decision.actions.append(action)
            continue
        try:
            validate_replay_action(
                dict(action),
                fleet_actions_allowed=True,
                carriage_actions_allowed=True,
                label=label,
            )
        except (TypeError, ValueError) as error:
            decision.errors.append(f"{label} dropped: {error}")
            decision.dropped += 1
            continue
        decision.actions.append(action)
    return decision


def _weekly_action_problem(action: dict[str, Any], index_key: str) -> str | None:
    if set(action) != {"type", index_key}:
        return (
            f"{action['type']} takes exactly 'type' and '{index_key}', "
            f"got keys {sorted(action)}"
        )
    value = action[index_key]
    if type(value) is not int or value < 0:
        return f"'{index_key}' must be a non-negative integer, got {value!r}"
    return None


def _weekly_lines(structured: dict[str, Any]) -> list[str]:
    weekly = structured.get("weekly")
    if not weekly:
        return []
    inventory = weekly["interchange"]["inventory"]
    placed = weekly["interchange"]["placed_station_indices"]
    lines = []
    if weekly["pending"]:
        menu = "; ".join(
            f"offer_index {o['index']}: {o['label']}" for o in weekly["offers"]
        )
        lines.append(
            "WEEKLY UPGRADE PENDING - game time is frozen until you choose one with "
            f'{{"type": "choose_offer", "offer_index": N}}. Offers: {menu}'
        )
    lines.append(
        f"Interchanges in inventory: {inventory}"
        + (
            "; place one with place_interchange on any station without one"
            if inventory
            else ""
        )
    )
    if placed:
        lines.append("Interchange stations: " + ", ".join(f"S{i}" for i in placed))
    return lines


def _station_lines(mediator: Any) -> list[str]:
    max_wait_ms = mediator.passenger_max_wait_time_ms
    overcrowding = mediator.game_over_rule == "overcrowding"
    limit_s = mediator.station_overcrowding_limit_ms / 1000
    lines = []
    for index, station in enumerate(mediator.stations):
        waiting = Counter(
            _shape_name(passenger.destination_shape.type)
            for passenger in station.passengers
        )
        detail = ", ".join(
            f"{shape} x{count}" for shape, count in sorted(waiting.items())
        )
        if overcrowding:
            timer_s = station.overcrowding_ms / 1000
            warning = f"; overcrowding timer {timer_s:.1f} of {_deadline_s(mediator, station, limit_s):.0f} s"
        else:
            longest = max((p.wait_ms for p in station.passengers), default=0)
            overdue = sum(1 for p in station.passengers if p.wait_ms >= max_wait_ms)
            warning = f"; longest wait {longest / 1000:.1f} s"
            if overdue:
                warning += f"; OVERDUE x{overdue}"
        tag = (
            " INTERCHANGE" if getattr(station, "is_interchange", False) is True else ""
        )
        lines.append(
            f"S{index}{tag} {_shape_name(station.shape.type)} at "
            f"({int(station.position.left)}, {int(station.position.top)}); "
            f"waiting: {detail or 'none'}" + warning
        )
    return lines


def _line_lines(mediator: Any) -> list[str]:
    station_index = {station.id: i for i, station in enumerate(mediator.stations)}
    lines = []
    for index, path in enumerate(mediator.paths):
        stops = [station_index.get(station.id) for station in path.stations]
        carriages = sum(len(metro.carriages) for metro in path.metros)
        line = (
            f"L{index}: stations {stops}{' loop' if path.is_looped else ''}; "
            f"trains {len(path.metros)}, carriages {carriages}"
        )
        pickable = getattr(mediator.ruleset, "drop_points", False)
        if getattr(mediator.ruleset, "train_relocation", False) and path.metros:
            line += "; " + ", ".join(
                f"train {k} {_train_status(metro, station_index, pickable, path)}"
                for k, metro in enumerate(path.metros)
            )
        lines.append(line)
    return lines or ["(no lines yet)"]


def _train_status(
    metro: Any, station_index: dict, pickable: bool = False, path: Any = None
) -> str:
    if getattr(metro, "relocation", None) is not None:
        return "moving to another spot"
    if metro.is_unassignment_queued:
        return "queued to leave"
    riders = len(metro.passengers)
    where = _train_position(metro, path, station_index) if path is not None else None
    station = metro.current_station
    if station is not None:
        note = "" if pickable else " (cannot be picked up)"
        text = f"stopped at S{station_index.get(station.id)}{note}, {riders} riders"
        return text + (f", next S{where[3]}" if where else "")
    text = f"running, {riders} riders"
    if where:
        hop, first, second, heading, at = where
        text += (
            f", on hop {hop} (S{first}-S{second}) at {at:.2f}, heading to S{heading}"
        )
    return text


def _train_position(
    metro: Any, path: Any, station_index: dict
) -> tuple[int, int, int, int, float] | None:
    """Where a train is, in move_locomotive's terms: its hop, the hop's two stations,
    the station it reaches next, and how far along the hop it is (``at``, 0 at the
    hop's first station). None when the train is not on the line's track."""

    from drop_points import hop_of

    hop = hop_of(path, metro)
    stations = list(path.stations)
    if hop is None or not stations or metro.current_segment is None:
        return None
    count = len(stations)
    second_at = (hop + 1) % count if path.is_looped else min(hop + 1, count - 1)
    index = path.segments.index(metro.current_segment)
    if index % 2 == 0:
        at = metro.current_segment.progress_of(metro.position)
    else:  # waiting on the padding at a station: at the end of the hop it just ran
        at = 1.0 if metro.is_forward else 0.0
    heading = second_at if metro.is_forward else hop
    if metro.current_station is not None and stations[heading] is metro.current_station:
        # Stopped at the station it was heading to: the next stop is one further on,
        # turning back at the end of an open line.
        step = 1 if metro.is_forward else -1
        heading += step
        if path.is_looped:
            heading %= count
        elif not 0 <= heading < count:
            heading -= 2 * step
    return (
        hop,
        station_index.get(stations[hop].id),
        station_index.get(stations[second_at].id),
        station_index.get(stations[heading].id),
        min(1.0, max(0.0, at)),
    )


def describe_state(
    mediator: Any,
    observation: dict[str, Any],
    *,
    feedback: list[str] | None = None,
    plan: str = "",
    map_text: str = "",
) -> str:
    """Summarise player state with authoritative status and rule-specific danger.

    ``map_text`` (the text player's map) goes after the state, before the plan."""

    structured = observation["structured"]
    next_slot = mediator.get_next_path_button_idx_to_purchase()
    next_price = (
        mediator.get_purchase_price_for_path_button_idx(next_slot)
        if next_slot is not None
        else None
    )
    currency = "line_credits" in structured
    if currency:
        next_line = (
            f"next line slot: path_index {next_slot} costs {next_price} credits"
            if next_slot is not None
            else "all line slots bought"
        )
    else:
        # No currency: lines come only from the weekly New Line offer.
        next_line = (
            f"{mediator.num_paths - mediator.unlocked_num_paths} more lines can be "
            "unlocked, only by a weekly New Line offer"
        )
    resources = [
        f"lines in use: {len(mediator.paths)} of {mediator.unlocked_num_paths} unlocked",
        next_line,
        f"locomotives available: {mediator.available_locomotives}",
        f"carriages available: {mediator.available_carriages}",
    ]
    if mediator.available_tunnels is not None:
        resources.append(f"tunnels available: {mediator.available_tunnels}")
    if mediator.game_over_rule == "overcrowding":
        worst_ms = max((s.overcrowding_ms for s in mediator.stations), default=0)
        danger = (
            f"Worst overcrowding timer: {worst_ms / 1000:.1f} s "
            f"(game ends at {mediator.station_overcrowding_limit_ms / 1000:.0f} s"
            + (
                " plus a 2 s grace, or more after a weekly choice; the station's "
                "line below gives its own end"
                if mediator.ruleset.original_overcrowding
                else ""
            )
            + ")."
        )
    else:
        overdue_now = sum(
            1
            for station in mediator.stations
            for passenger in station.passengers
            if passenger.wait_ms >= mediator.passenger_max_wait_time_ms
        )
        danger = (
            f"Overdue passengers now: {overdue_now} "
            f"(game ends at {mediator.overdue_passenger_threshold})."
        )
    sections = [
        "GAME OVER (game_over=true)."
        if mediator.is_game_over
        else "GAME RUNNING (game_over=false). Continue playing.",
        f"Game time {structured['time_ms'] / 1000:.1f} s. "
        f"Delivered {structured['deliveries']}. "
        + (f"Line credits {structured['line_credits']}. " if currency else "")
        + danger,
        "Stations:\n" + "\n".join(_station_lines(mediator)),
        "Lines:\n" + "\n".join(_line_lines(mediator)),
        "Resources: " + "; ".join(resources),
    ]
    weekly = _weekly_lines(structured)
    if weekly:
        sections.append("Weekly upgrades:\n" + "\n".join(weekly))
    if map_text:
        sections.append("Map:\n" + map_text)
    if plan:
        sections.append(f"Your plan last turn: {plan}")
    if feedback:
        sections.append("Last turn results:\n" + "\n".join(feedback))
    return "\n\n".join(sections)


def _deadline_s(mediator: Any, station: Any, limit_s: float) -> float:
    """Where a station's game over falls: the limit, plus its grace under the
    original's timer (``overcrowding_original``)."""

    if not mediator.ruleset.original_overcrowding:
        return limit_s
    grace_ms = getattr(station, "overcrowding_grace_ms", 2000)
    return limit_s + grace_ms / 1000
