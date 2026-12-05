"""Greedy csim evaluation with an optional rule on the weekly offer.

--prefer KIND moves that offer kind (e.g. new_line) to the front of the ranking whenever
it is offered; everything else is the unchanged greedy player. Prints per-seed and mean
deliveries, and the paired difference against a baseline validation JSON if given.

Example: python scripts/eval_offer_rule.py output/edit-policy/ppo-d2lr1e4/best.pt \
             --prefer new_line --seeds 8 18 28 --baseline output/edit-policy/ppo2-wsd/baseline-validation.json
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "csim"), str(ROOT / "src")]


def play(job):
    checkpoint, seed, prefer, fill, design = job
    import torch

    torch.set_num_threads(1)
    import rl  # noqa: F401
    import csim_rollout
    from env_observation_extras import OFFER_KIND_CODES
    from rl.graph import KIND_INDEX
    from rl.play import policy_ranker
    from rl.training import load_policy

    policy, meta = load_policy(Path(checkpoint))
    base = policy_ranker(policy)
    if prefer:
        code, kind = OFFER_KIND_CODES[prefer], KIND_INDEX["choose_offer"]

        create = KIND_INDEX["create"]

        def ranker(_policy):
            def rank(graph):
                order, gap_for = base(graph)
                front = [i for i in order if int(graph.candidate_kind[i]) == kind and int(graph.candidate_offer[i]) == code]
                if fill and not front and graph.lines.shape[0] < state["unlocked"]:
                    # A line slot is free: take the policy's best-scored create.
                    front = [i for i in order if int(graph.candidate_kind[i]) == create][:1]
                return front + [i for i in order if i not in front], gap_for

            return rank

        csim_rollout.policy_ranker = ranker
        state = {"unlocked": 3}
        graph_fn = csim_rollout.CsimEnv.graph if hasattr(csim_rollout, "CsimEnv") else None

        def tracked(env_self):
            state["unlocked"] = env_self.observe()["structured"]["line_limits"]["unlocked"] if fill else 3
            return graph_fn(env_self)

        if fill and graph_fn is not None:
            csim_rollout.CsimEnv.graph = tracked
    if design:
        # Hybrid: a second (expert-cloned) policy decides weekly offers, and any
        # create / close_loop it ranks first; the main policy plays the rest.
        expert, _ = load_policy(Path(design))
        expert_rank = policy_ranker(expert)
        offer, lines = KIND_INDEX["choose_offer"], (KIND_INDEX["create"], KIND_INDEX["close_loop"])

        def hybrid(_policy):
            def rank(graph):
                order, gap_for = base(graph)
                e_order, _ = expert_rank(graph)
                top = int(graph.candidate_kind[e_order[0]])
                if top == offer or top in lines:
                    return [e_order[0]] + [i for i in order if i != e_order[0]], gap_for
                return order, gap_for

            return rank

        csim_rollout.policy_ranker = hybrid
    result = csim_rollout.play_greedy(policy, seed, meta["rules_preset"], 3_600_000)
    return seed, result.deliveries, result.game_over, result.edits_by_kind.get("create", 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--prefer", default="")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8, 319, 10)))
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--design", default="", help="checkpoint that decides offers/creates/loops (hybrid)")
    parser.add_argument("--fill-lines", action="store_true", help="with --prefer: create a line whenever a slot is free")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--save", type=Path, help="write per-seed rows (validation JSON format) here")
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.procs) as pool:
        rows = sorted(pool.map(play, [(args.checkpoint, s, args.prefer, args.fill_lines, args.design) for s in args.seeds]))
    mean = sum(r[1] for r in rows) / len(rows)
    print(f"prefer={args.prefer or 'none'} fill={args.fill_lines} design={args.design or 'none'}: mean {mean:.1f} over {len(rows)} seeds; all game over {all(r[2] for r in rows)}; creates/game {sum(r[3] for r in rows)/len(rows):.1f}")
    print(" ".join(f"{r[0]}:{r[1]}" for r in rows))
    if args.save:
        args.save.write_text(json.dumps([{"seed": r[0], "deliveries": r[1], "game_over": r[2]} for r in rows], indent=1))
    if args.baseline:
        base = {r["seed"]: r["deliveries"] for r in json.loads(args.baseline.read_text())}
        diffs = [r[1] - base[r[0]] for r in rows if r[0] in base]
        m = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / max(len(diffs) - 1, 1))
        print(f"paired vs baseline: {m:+.1f} ± {1.96 * sd / math.sqrt(len(diffs)):.1f} (95% CI, n={len(diffs)})")


if __name__ == "__main__":
    main()
