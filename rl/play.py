"""Play full ``MiniMetroEnv`` games with a scored-edit policy.

Each decision builds the state's graph, ranks every candidate edit, and applies them
best-first until the env accepts one (the env rejects without changing state the few
edits the enumerator cannot rule out). The gap head then says how long to let time
run, which advances through the VLM harness's own clock (``vlm.harness.advance_turn``:
the 60 Hz step pattern, stopping early when a station opens or a weekly offer is
held), so policy and expert games run on the same time base.

Guards keep a weak policy from stalling the game:

- at most ``MAX_ACTIONS_PER_TURN`` zero-gap edits in a row, then one expert-length
  turn (``DEFAULT_TURN_MS``) of waiting, like the VLM's per-turn action cap;
- at most ``MAX_TRIES`` candidates per decision; if none is accepted, time runs for
  one turn;
- a chosen ``wait`` runs time for its gap, or one turn when the gap is 0;
- while a weekly offer is held, time cannot run, so a decision that wants to wait
  (or has hit the zero-gap cap) takes the best-ranked ``choose_offer`` instead.

A game ends at game over, after ``max_ms`` of game time, or, flagged ``stalled``,
after ``STALL_DECISIONS`` decisions in a row with no game time passing. Every step goes through
``RecordingEnv``, so each game is a v9 record that replays exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

import torch

from env import MiniMetroEnv
from harness.game import DEFAULT_TURN_MS, TurnClock, advance_turn
from harness.prompt import MAX_ACTIONS_PER_TURN
from harness.records.recorder import RecordingEnv
from rl.edit_actions import Edit, edit_action
from rl.graph import GAP_BIN_EDGES_MS, SHOP_KINDS, EditGraph, build_graph
from rl.model import EditPolicy, collate

MAX_TRIES = 20
STALL_DECISIONS = 64
LAST_GAP_MS = 60_000  # wait for the open-ended last gap bin
DEFAULT_MAX_MS = 1_200_000

# (candidates best first, gap in ms for the accepted candidate's index)
Ranker = Callable[[EditGraph], Tuple[List[int], Callable[[int], int]]]


@dataclass
class GameResult:
    seed: int
    deliveries: int = 0
    time_ms: int = 0
    game_over: bool = False
    decisions: int = 0
    edits: int = 0
    rejected: int = 0
    forced_waits: int = 0
    stalled: bool = False
    edits_by_kind: Dict[str, int] = field(default_factory=dict)


def gap_ms(bin_index: int) -> int:
    """Time to run for a gap bin: 0 for bin 0, else the bin's upper edge."""

    if bin_index < len(GAP_BIN_EDGES_MS):
        return GAP_BIN_EDGES_MS[bin_index]
    return LAST_GAP_MS


def policy_ranker(policy: EditPolicy) -> Ranker:
    @torch.no_grad()
    def rank(graph: EditGraph):
        batch = collate([graph])
        output = policy(batch)
        order = torch.argsort(output["logits"], descending=True).tolist()

        def gap_for(index: int) -> int:
            logits = policy.gap_logits(output, batch, torch.tensor([index]))
            return gap_ms(int(logits.argmax(-1)))

        return order, gap_for

    return rank


def random_ranker(seed: int) -> Ranker:
    """Uniform baseline: random candidate order and a random gap bin."""

    rng = random.Random(seed)

    def rank(graph: EditGraph):
        order = list(range(len(graph.candidates)))
        rng.shuffle(order)
        return order, lambda index: gap_ms(rng.randrange(len(GAP_BIN_EDGES_MS) + 1))

    return rank


def play_game(
    ranker: Ranker,
    seed: int,
    rules_preset: str,
    *,
    max_ms: int = DEFAULT_MAX_MS,
    meta: Dict[str, Any] | None = None,
    on_decision: Callable[[RecordingEnv, Dict[str, Any], bool], None] | None = None,
    env: RecordingEnv | None = None,
) -> Tuple[GameResult, RecordingEnv]:
    """Play one game; returns its result and the recording env (``env.save``).

    ``on_decision(env, state, turn_start)`` sees each decision's state before the
    policy acts; ``turn_start`` is true when game time ran since the last decision
    (or the game just began), the points where the VLM expert takes a turn.
    """

    if env is None:
        env = RecordingEnv(MiniMetroEnv(rules_preset=rules_preset), meta=meta or {})
        env.reset(seed=seed)
    # else: continue an env that is already reset (expert takeover: BC plays first).
    clock = TurnClock()
    result = GameResult(seed=seed)
    streak = still = 0
    last_ms = env.mediator.time_ms
    turn_start = True
    while not env.mediator.is_game_over and env.mediator.time_ms < max_ms:
        still = still + 1 if env.mediator.time_ms == last_ms else 0
        last_ms = env.mediator.time_ms
        if still >= STALL_DECISIONS:
            result.stalled = True
            break
        result.decisions += 1
        state = env.observe()["structured"]
        turn_start = turn_start or still == 0
        if on_decision is not None:
            on_decision(env, state, turn_start)
        turn_start = False
        graph = build_graph(state)
        order, gap_for = ranker(graph)
        pending = bool((state.get("weekly") or {}).get("pending"))
        if pending and streak >= MAX_ACTIONS_PER_TURN:
            order = [i for i in order if graph.candidates[i].kind in SHOP_KINDS]
        accepted, tries = None, 0
        for index in order[:MAX_TRIES]:
            tries += 1
            edit: Edit = graph.candidates[index]
            info = env.step(edit_action(edit, state))[3]
            if info["action_ok"]:
                accepted = index
                break
        result.rejected += tries - (accepted is not None)
        if accepted is None:
            result.forced_waits += 1
            streak = 0
            advance_turn(env, DEFAULT_TURN_MS, clock)
            continue
        kind = graph.candidates[accepted].kind
        result.edits += 1
        result.edits_by_kind[kind] = result.edits_by_kind.get(kind, 0) + 1
        wait = gap_for(accepted)
        if kind == "wait":  # like an idle expert turn, waiting lets time run
            wait = wait or DEFAULT_TURN_MS
        streak = streak + 1 if wait == 0 else 0
        if streak >= MAX_ACTIONS_PER_TURN and not env.mediator.is_week_boundary_pending:
            result.forced_waits += 1
            streak = 0
            wait = DEFAULT_TURN_MS
        if wait > 0:
            if env.mediator.is_week_boundary_pending:
                streak = MAX_ACTIONS_PER_TURN  # next decision must choose an offer
            else:
                advance_turn(env, wait, clock)
    result.deliveries = env.mediator.deliveries
    result.time_ms = env.mediator.time_ms
    result.game_over = env.mediator.is_game_over
    return result, env
