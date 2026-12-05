"""A deterministic scripted player for whole-game regression goldens.

It chains consecutive stations into short lines that share end stations (so
riders transfer), takes the first weekly offer, and runs time in the agent
harness's 5-second turns. Every call goes through ``RecordingEnv``, whose
checkpoints carry the full-state digest every 240 calls.
"""

from __future__ import annotations

from typing import Any

from env import MiniMetroEnv
from harness.game import TurnClock, advance_turn
from harness.records.recorder import RecordingEnv


def connect_neighbours(env: Any) -> None:
    mediator = env.mediator
    if mediator.is_week_boundary_pending:
        env.step({"type": "choose_offer", "offer_index": 0})
        return
    count = len(mediator.stations)
    for start in range(0, count - 1, 2):
        stop = min(start + 3, count)
        stations = mediator.stations[start:stop]
        if any(all(s in path.stations for s in stations) for path in mediator.paths):
            continue
        _, _, _, info = env.step(
            {"type": "create_path", "stations": list(range(start, stop)), "loop": False}
        )
        if not info["action_ok"]:
            return
        env.step({"type": "assign_locomotive", "path_index": len(mediator.paths) - 1})


def churn_lines(env: Any, turn: int) -> None:
    """Edit lines under moving trains: replace one every 6 turns, remove one every 10.

    A replacement alternately drops a line's second station and appends the
    first station it lacks, so riders aboard and waiting must replan; a removed
    line is redrawn by ``connect_neighbours`` on a later turn. Edits the game
    refuses (a train mid-manoeuvre) stay in the record as rejections.
    """
    mediator = env.mediator
    if mediator.is_week_boundary_pending or not mediator.paths:
        return
    if turn % 10 == 9 and len(mediator.paths) > 1:
        env.step({"type": "remove_path", "path_index": len(mediator.paths) - 1})
        return
    if turn % 6 != 3:
        return
    index = (turn // 6) % len(mediator.paths)
    stations = [mediator.stations.index(s) for s in mediator.paths[index].stations]
    if len(stations) >= 3 and turn % 12 == 3:
        stations = stations[:1] + stations[2:]
    else:
        stations += [i for i in range(len(mediator.stations)) if i not in stations][:1]
    env.step(
        {
            "type": "replace_path",
            "path_index": index,
            "stations": stations,
            "loop": False,
        }
    )


def play(preset: str, seed: int, minutes: int, churn: bool = False) -> dict[str, Any]:
    env = RecordingEnv(MiniMetroEnv(rules_preset=preset))
    env.reset(seed=seed)
    clock = TurnClock()
    turn = 0
    while not env.mediator.is_game_over and env.mediator.time_ms < minutes * 60_000:
        connect_neighbours(env)
        if churn:
            churn_lines(env, turn)
        advance_turn(env, 5_000, clock)
        turn += 1
    record = env.record()
    return {
        "preset": preset,
        "seed": seed,
        "minutes": minutes,
        "churn": churn,
        "calls": len(record.calls),
        "checkpoints": record.checkpoints,
        "final_state": record.final_state,
    }
