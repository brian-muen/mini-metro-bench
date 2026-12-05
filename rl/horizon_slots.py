"""Keep one C city in each worker and collect a fixed number of decisions.

A city that dies is replaced. A city still alive at the limit is cut, and the
same worker continues it on the next collection. The Python game is not held
open across updates.
"""

from __future__ import annotations

import multiprocessing
import pickle
import threading
from pathlib import Path

import torch

from rl.grpo_rollout import load_csim
from rl.model import collate
from rl.packed_steps import PackedSteps
from rl.ppo_rollout import Trajectory
from rl.training import load_policy


class _ForcedNewLine:
    """Proxy for a CsimEnv's C library that sometimes accepts the New Line offer itself.

    The first time a week's pending offer is checked, with probability ``p`` and when
    New Line is among the offers, the proxy takes it with ``env.step`` before the policy
    sees the week. The policy records no decision for it (time does not pass while a
    week is held, so no reward is moved), so PPO stays on-policy while its cities reach
    states with more lines than it would choose on its own. Everything else forwards.
    """

    def __init__(self, env, lib):
        self._env, self._lib = env, lib
        self.p, self.rng, self._decided, self._busy = 0.0, None, set(), False

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def csim_week_pending(self, world):
        pending = self._lib.csim_week_pending(world)
        if not pending or self._busy or self.p <= 0 or world != self._env.world:
            return pending
        week = (id(world), self._lib.csim_time_ms(world) // 1000)
        if week in self._decided:
            return pending
        self._decided.add(week)
        if self.rng.random() >= self.p:
            return pending
        from env_observation_extras import OFFER_KIND_CODES
        from rl.graph import KIND_INDEX

        self._busy = True
        try:
            graph = self._env.graph()
            for index, edit in enumerate(graph.candidates):
                if (
                    int(graph.candidate_kind[index]) == KIND_INDEX["choose_offer"]
                    and int(graph.candidate_offer[index]) == OFFER_KIND_CODES["new_line"]
                ):
                    from csim_graph import graph_action

                    self._env.step(graph_action(graph, edit), observe=False)
                    break
        finally:
            self._busy = False
        return self._lib.csim_week_pending(world)


def _fill(job, env, hand):
    player = load_csim()
    policy, _meta = load_policy(Path(job["checkpoint"]))
    policy.eval()
    remaining = job["decisions"]
    born = 0
    empties = 0
    trajectories = []
    preset = job["preset"]
    while remaining > 0:
        if (
            env is None
            or hand is None
            or hand.get("closed")
            or env.lib.csim_game_over(env.world)
        ):
            if env is None:
                env = player.open_env(preset)
                if job.get("force_new_line_p", 0) > 0:
                    env.lib = _ForcedNewLine(env, env.lib)
            sampling_seed = job["sampling_seed"] + born
            born += 1
            env.reset(job["map_seed"])
            hand = player.fresh_hand(job["map_seed"], sampling_seed)
        if isinstance(env.lib, _ForcedNewLine):
            import random

            env.lib.p = job.get("force_new_line_p", 0)
            env.lib.rng = random.Random(job["sampling_seed"] * 7919 + born)
        episode, rewards, values, elapsed = player.advance(
            policy,
            env,
            hand,
            job["max_ms"],
            remaining,
        )
        if not episode.steps:
            empties += 1
            if empties > 1:
                raise RuntimeError(
                    f"map {job['map_seed']} produced no decision before the horizon. "
                    "The time budget may already be spent; raise --max-minutes."
                )
            hand = {"closed": True}
            continue
        empties = 0
        remaining -= len(episode.steps)
        bootstrap = 0.0
        end_stations = None
        end_lines = 0
        if episode.bootstrap_graph is not None:
            with torch.inference_mode():
                value = policy(collate([episode.bootstrap_graph]))["value"][0]
            bootstrap = float(value)
            end_stations = episode.bootstrap_graph.stations
            end_lines = int(episode.bootstrap_graph.lines.shape[0])
            episode.bootstrap_graph = None
        if sum(rewards) != episode.deliveries:
            raise RuntimeError(
                f"horizon ledger {sum(rewards)} deliveries differs from "
                f"{episode.deliveries} on map {episode.seed}"
            )
        trajectories.append(
            Trajectory(episode, rewards, values, elapsed, bootstrap, end_stations, end_lines)
        )
        if episode.termination != "horizon":
            hand = {"closed": True}
    return env, hand, trajectories


def slot_worker(inbox, outbox):
    torch.set_num_threads(1)
    env = None
    hand = None
    try:
        while True:
            job = inbox.get()
            if job is None:
                break
            try:
                env, hand, trajectories = _fill(job, env, hand)
                for item in trajectories:
                    item.episode.steps = PackedSteps(item.episode.steps)
                outbox.put([pickle.dumps(item, protocol=5) for item in trajectories])
            except Exception as error:
                outbox.put(error)
                break
    finally:
        if env is not None:
            env.close()


class HorizonSlots:
    """One persistent process per city."""

    def __init__(self, workers):
        if type(workers) is not int or workers < 1:
            raise ValueError(
                f"workers {workers!r} must be a positive integer so each city has a process"
            )
        context = multiprocessing.get_context("spawn")
        self.inboxes = []
        self.outboxes = []
        self.processes = []
        self.busy = False
        for _ in range(workers):
            inbox = context.Queue()
            outbox = context.Queue()
            process = context.Process(target=slot_worker, args=(inbox, outbox))
            process.start()
            self.inboxes.append(inbox)
            self.outboxes.append(outbox)
            self.processes.append(process)

    def start(self, checkpoint, decisions, map_seed, sampling_seed, max_ms, preset, force_new_line_p=0.0):
        if self.busy:
            raise RuntimeError(
                "a horizon collection is already running; wait for it before starting another"
            )
        if decisions < 1:
            raise ValueError(
                f"decisions {decisions!r} must be positive; a horizon update collects that many per city"
            )
        self.busy = True
        self.received = [None] * len(self.outboxes)
        for index, inbox in enumerate(self.inboxes):
            inbox.put(
                {
                    "checkpoint": str(checkpoint),
                    "decisions": decisions,
                    "map_seed": map_seed,
                    "sampling_seed": sampling_seed + index * 100_003,
                    "max_ms": max_ms,
                    "preset": preset,
                    "force_new_line_p": force_new_line_p,
                }
            )
        # Pipe reads release the GIL, so draining the workers here overlaps
        # with the learner's step instead of following it.
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        self.receiver.start()

    def _receive(self):
        for index, outbox in enumerate(self.outboxes):
            self.received[index] = outbox.get()

    def join(self):
        if not self.busy:
            raise RuntimeError(
                "no horizon collection is running; start one before joining it"
            )
        self.busy = False
        self.receiver.join()
        payloads = []
        for index, item in enumerate(self.received):
            if isinstance(item, Exception):
                raise RuntimeError(f"horizon city {index} failed: {item}") from item
            if not item:
                raise RuntimeError(
                    f"horizon city {index} returned no decisions. "
                    "The city produced an empty fragment; discard this run."
                )
            payloads.extend(item)
        return payloads

    def close(self):
        for inbox in self.inboxes:
            inbox.put(None)
        for process in self.processes:
            process.join(timeout=30)
        self.busy = False
