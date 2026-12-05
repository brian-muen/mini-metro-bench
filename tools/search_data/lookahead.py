"""BC policy + short lookahead on csim forks. Same turn rules as play_greedy."""
import sys, os, statistics, multiprocessing as mp, time
sys.path[:0] = [os.getcwd(), os.getcwd() + '/src', os.getcwd() + '/csim']
import torch
from csim_graph import graph_action
from harness.game import DEFAULT_TURN_MS
from harness.prompt import MAX_ACTIONS_PER_TURN
from rl.graph import SHOP_KINDS
from rl.play import MAX_TRIES, policy_ranker

class St:
    __slots__ = ('streak', 'carry', 'step')
    def __init__(s, streak=0, carry=0, step=0): s.streak, s.carry, s.step = streak, carry, step
    def copy(s): return St(s.streak, s.carry, s.step)

def coast(env, wait, st, max_ms):
    if wait <= 0 or env.lib.csim_week_pending(env.world): 
        if wait > 0: st.carry = 0
        return
    budget = st.carry + min(wait, max_ms - env.lib.csim_time_ms(env.world))
    st.carry, st.step, _ = env.coast(budget, st.step)
    if env.lib.csim_game_over(env.world): st.carry = 0

def finish(env, graph, index, gap_for, st, max_ms):
    """Wait/turn bookkeeping after edit ``index`` was accepted (play_greedy's rules)."""
    kind = graph.candidates[index].kind
    wait = gap_for(index)
    if kind == 'wait': wait = wait or DEFAULT_TURN_MS
    st.streak = st.streak + 1 if wait == 0 else 0
    held = bool(env.lib.csim_week_pending(env.world))
    if st.streak >= MAX_ACTIONS_PER_TURN and not held:
        st.streak = 0; wait = DEFAULT_TURN_MS
    if wait > 0:
        if held: st.streak = MAX_ACTIONS_PER_TURN
        else: coast(env, wait, st, max_ms)

def order_for(env, graph, rank, st):
    order, gap_for = rank(graph)
    if env.lib.csim_week_pending(env.world) and st.streak >= MAX_ACTIONS_PER_TURN:
        order = [i for i in order if graph.candidates[i].kind in SHOP_KINDS]
    return order, gap_for

def greedy_step(env, rank, st, max_ms):
    graph = env.graph(); order, gap_for = order_for(env, graph, rank, st)
    for index in order[:MAX_TRIES]:
        if env.step(graph_action(graph, graph.candidates[index]), observe=False)[3]['action_ok']:
            finish(env, graph, index, gap_for, st, max_ms); return
    st.streak = 0; coast(env, DEFAULT_TURN_MS, st, max_ms)

def rollout_score(env, rank, st, horizon_ms, max_ms):
    lib, w = env.lib, env.world
    t0, d0 = lib.csim_time_ms(w), lib.csim_deliveries(w)
    end = min(max_ms, t0 + horizon_ms); still = 0; last = t0
    while not lib.csim_game_over(w) and lib.csim_time_ms(w) < end:
        greedy_step(env, rank, st, end)
        now = lib.csim_time_ms(w); still = still + 1 if now == last else 0; last = now
        if still >= 64: break
    gained = lib.csim_deliveries(w) - d0
    if lib.csim_game_over(w):  # dying early is worth far less than surviving
        return gained - 10_000 + (lib.csim_time_ms(w) - t0) / 100
    return gained

def play_search(policy, seed, preset, max_ms, K, H):
    import csim_rollout
    env = csim_rollout.open_env(preset); env.reset(seed)
    rank = policy_ranker(policy); st = St(); lib, w = env.lib, env.world
    still = 0; last = lib.csim_time_ms(w); searched = 0
    try:
        while not lib.csim_game_over(w) and lib.csim_time_ms(w) < max_ms:
            now = lib.csim_time_ms(w); still = still + 1 if now == last else 0; last = now
            if still >= 64: break
            graph = env.graph(); order, gap_for = order_for(env, graph, rank, st)
            options = []
            for index in order[:MAX_TRIES]:
                f = env.fork()
                ok = f.step(graph_action(graph, graph.candidates[index]), observe=False)[3]['action_ok']
                if ok:
                    s2 = st.copy(); finish(f, graph, index, gap_for, s2, max_ms)
                    options.append((index, f, s2))
                    if len(options) >= K: break
                else: f.close()
            if not options:
                st.streak = 0; coast(env, DEFAULT_TURN_MS, st, max_ms); continue
            if len(options) == 1:
                best = options[0][0]
            else:
                searched += 1
                scores = [(rollout_score(f, rank, s2, H, max_ms), -k, index) for k, (index, f, s2) in enumerate(options)]
                best = max(scores)[2]
            for _, f, _ in options: f.close()
            env.step(graph_action(graph, graph.candidates[best]), observe=False)
            finish(env, graph, best, gap_for, st, max_ms)
        return lib.csim_deliveries(w), lib.csim_time_ms(w), searched
    finally:
        env.close()

def work(args):
    ck, seed, K, H = args
    torch.set_num_threads(1)
    from rl.training import load_policy
    global _c
    try: _c
    except NameError: _c = {}
    if ck not in _c: _c[ck] = load_policy(ck)
    p, m = _c[ck]
    t = time.perf_counter()
    d, tm, n = play_search(p, seed, m['rules_preset'], int(os.environ.get('MAXMS', '1200000')), K, H)
    return seed, d, tm, n, time.perf_counter() - t

if __name__ == '__main__':
    ck, K, H, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(os.environ.get('PROCS', '10'))
    with mp.get_context('fork').Pool(procs) as pool:
        res = pool.map(work, [(ck, s, K, H) for s in range(1000, 1000 + n)], chunksize=1)
    d = [r[1] for r in res]
    print(f'K={K} H={H/1000:.0f}s  mean {statistics.mean(d):.1f} ± {statistics.stdev(d)/len(d)**.5:.1f}  median {statistics.median(d):.0f}  max {max(d)}  len {statistics.mean(r[2] for r in res)/1000:.0f}s  wall/game {statistics.mean(r[4] for r in res):.0f}s  {ck}', flush=True)


# --- batched lockstep rollouts -------------------------------------------
# The K rollouts of one decision advance together: each step builds every live
# fork's graph and scores them in one forward pass. Policy inference is ~80%
# of rollout time and mostly per-op overhead, so batching amortizes it.

def batched_ranker(policy):
    from rl.model import collate
    from rl.play import gap_ms

    @torch.no_grad()
    def rank_many(graphs):
        batch = collate(graphs)
        output = policy(batch)
        logits = output["logits"]
        out, offset = [], 0
        for g in graphs:
            n = len(g.candidates)
            order = torch.argsort(logits[offset:offset + n], descending=True).tolist()
            base = offset

            def gap_for(index, base=base):
                gl = policy.gap_logits(output, batch, torch.tensor([base + index]))
                return gap_ms(int(gl.argmax(-1)))

            out.append((order, gap_for))
            offset += n
        return out

    rank_many.policy = policy
    return rank_many


def rollout_scores(forks, rank_many, horizon_ms, max_ms):
    """Batched equivalent of [rollout_score(f, ., s, H, max_ms) for f, s in forks]."""
    n = len(forks)
    lib = forks[0][0].lib
    t0 = [lib.csim_time_ms(f.world) for f, _ in forks]
    d0 = [lib.csim_deliveries(f.world) for f, _ in forks]
    end = [min(max_ms, t + horizon_ms) for t in t0]
    last = list(t0); still = [0] * n
    live = [i for i in range(n)]
    while True:
        live = [i for i in live
                if not lib.csim_game_over(forks[i][0].world)
                and lib.csim_time_ms(forks[i][0].world) < end[i] and still[i] < 64]
        if not live: break
        graphs = [forks[i][0].graph() for i in live]
        ranked = rank_many(graphs)
        for i, graph, (order, gap_for) in zip(live, graphs, ranked):
            env, st = forks[i]
            if lib.csim_week_pending(env.world) and st.streak >= MAX_ACTIONS_PER_TURN:
                order = [j for j in order if graph.candidates[j].kind in SHOP_KINDS]
            for index in order[:MAX_TRIES]:
                if env.step(graph_action(graph, graph.candidates[index]), observe=False)[3]['action_ok']:
                    finish(env, graph, index, gap_for, st, end[i]); break
            else:
                st.streak = 0; coast(env, DEFAULT_TURN_MS, st, end[i])
            now = lib.csim_time_ms(env.world)
            still[i] = still[i] + 1 if now == last[i] else 0; last[i] = now
    # VALUE=<reward_scale inverse, e.g. 100>: score = deliveries in the horizon
    # + the critic's estimate of every later delivery (0 after game over),
    # instead of horizon deliveries with a flat death penalty.
    value_scale = float(os.environ.get('VALUE', 0))
    tail = [0.0] * n
    if value_scale > 0:
        from rl.model import collate
        alive = [i for i in range(n) if not lib.csim_game_over(forks[i][0].world)]
        if alive:
            with torch.no_grad():
                v = rank_many.policy(collate([forks[i][0].graph() for i in alive]))['value']
            for i, x in zip(alive, v.tolist()):
                tail[i] = value_scale * x
    scores = []
    for i, (env, _) in enumerate(forks):
        gained = lib.csim_deliveries(env.world) - d0[i]
        if value_scale > 0:
            gained += tail[i]
        elif lib.csim_game_over(env.world):
            gained = gained - 10_000 + (lib.csim_time_ms(env.world) - t0[i]) / 100
        scores.append(gained)
    return scores
