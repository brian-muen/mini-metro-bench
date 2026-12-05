"""Play lookahead-search games on csim and save them as compact replay logs.

Each game is the exact sequence of env.step / env.coast calls on the real game
plus a label at every decision, so a loader can rebuild every graph by replay.
"""
import sys, os, json, gzip, time, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lookahead as la
from lookahead import *  # noqa

class Recorder:
    def __init__(self, env): self.env, self.calls = env, []
    def __getattr__(self, name): return getattr(self.env, name)
    def step(self, action, observe=True):
        out = self.env.step(action, observe=observe); self.calls.append(['s', action]); return out
    def coast(self, budget, step):
        out = self.env.coast(budget, step); self.calls.append(['c', budget, step]); return out
    def fork(self): return self.env.fork()
    def graph(self): return self.env.graph()
    def close(self): self.env.close()

def play_and_log(policy, seed, preset, max_ms, K, H, play='search', player=None):
    """``play='search'`` plays the searched move (expert iteration);
    ``play='bc'`` labels with the search but plays BC's own top accepted move,
    so the labels sit on plain BC's states (DAgger).

    ``player`` (a second policy, env PLAYER=<checkpoint>) is the policy whose
    states get labelled: with play='bc' it picks the move actually played, and
    that move is always the first searched option. ``policy`` still proposes the
    other options, plays the rollouts and supplies the critic (VALUE), so a BC
    player without a trained value head can be labelled by a PPO searcher."""
    import csim_rollout
    from rl.graph import gap_bin
    raw = csim_rollout.open_env(preset); raw.reset(seed); env = Recorder(raw)
    rank = policy_ranker(policy); rank_many = batched_ranker(policy); M = int(os.environ.get('M', 0))
    prank = policy_ranker(player) if player is not None else None
    st = St(); lib, w = raw.lib, raw.world
    still = 0; last = lib.csim_time_ms(w)
    try:
        while not lib.csim_game_over(w) and lib.csim_time_ms(w) < max_ms:
            now = lib.csim_time_ms(w); still = still + 1 if now == last else 0; last = now
            if still >= 64: break
            graph = env.graph(); order, gap_for = order_for(env, graph, rank, st)
            if prank is not None:
                porder, pgap = order_for(env, graph, prank, st)
                pmove = None
                for index in porder[:MAX_TRIES]:
                    f = env.fork(); ok = f.step(graph_action(graph, graph.candidates[index]), observe=False)[3]['action_ok']; f.close()
                    if ok: pmove = index; break
                if pmove is not None:
                    order = [pmove] + [i for i in order if i != pmove]
                    sgap = gap_for
                    gap_for = lambda i, sgap=sgap, pgap=pgap, pmove=pmove: pgap(i) if i == pmove else sgap(i)
            options = []
            for index in order[:MAX_TRIES]:
                f = env.fork()
                if f.step(graph_action(graph, graph.candidates[index]), observe=False)[3]['action_ok']:
                    s2 = st.copy(); finish(f, graph, index, gap_for, s2, max_ms)
                    options.append((index, f, s2))
                    if len(options) >= K: break
                else: f.close()
            line_decision = False
            if options and os.environ.get('LINE_OPTS'):
                # Line design: the policy ranks line moves low, so top-K search never
                # tries them. Also search every weekly offer, the policy's best
                # LINE_CREATES creates and its best close_loop.
                kinds = [graph.candidates[i].kind for i in order]
                n_create = int(os.environ.get('LINE_CREATES', 2))
                extra = [i for i, k in zip(order, kinds) if k == 'choose_offer']
                extra += [i for i, k in zip(order, kinds) if k == 'create'][:n_create]
                if os.environ.get('LINE_LOOPS', '1') == '1':
                    extra += [i for i, k in zip(order, kinds) if k == 'close_loop'][:1]
                have = {o[0] for o in options}
                for index in extra:
                    if index in have: continue
                    f = env.fork()
                    if f.step(graph_action(graph, graph.candidates[index]), observe=False)[3]['action_ok']:
                        s2 = st.copy(); finish(f, graph, index, gap_for, s2, max_ms)
                        options.append((index, f, s2)); have.add(index)
                    else: f.close()
            if len(options) > 1:
                line_decision = any(graph.candidates[o[0]].kind in ('create', 'close_loop', 'choose_offer') for o in options)
            H_here = int(os.environ.get('LINE_H', H)) if line_decision else H
            if not options:
                st.streak = 0; coast(env, DEFAULT_TURN_MS, st, max_ms); continue
            futures = None
            if len(options) == 1: best = options[0][0]; scores = []
            elif M > 0:
                # Robust labels: score every option over M reseeded futures
                # (one batched lockstep of K*M forks) and rank by the mean, so
                # a label reflects what the state predicts, not one replayed future.
                forks = []
                for r in range(M):
                    for k, (index, f, s2) in enumerate(options):
                        g = f.fork(); rs = (seed * 1_000_003 + lib.csim_time_ms(w) * 7 + r) & (2**63 - 1)
                        if os.environ.get('RESEED_SCHEDULE'):
                            # Also redraw every unopened station: the fork must not know the future map.
                            lib.csim_native_reseed_schedule(g.world, rs)
                        else:
                            lib.csim_reseed(g.world, rs)
                        forks.append((g, s2.copy()))
                flat = rollout_scores(forks, rank_many, H_here, max_ms)
                for g, _ in forks: g.close()
                per = [flat[r * len(options) + k] for k in range(len(options)) for r in range(M)]
                per = [per[k * M:(k + 1) * M] for k in range(len(options))]
                scores = [(sum(v) / M, -k, index, v) for k, ((index, _, _), v) in enumerate(zip(options, per))]
                best = max(scores)[2]
                scores = [(sc, k, i) for sc, k, i, _ in scores]
                futures = [[int(i), [float(x) for x in v]] for (i, _, _), v in zip(options, per)]
            else:
                scores = [(rollout_score(f, rank, s2, H_here, max_ms), -k, index) for k, (index, f, s2) in enumerate(options)]
                best = max(scores)[2]
            for _, f, _ in options: f.close()
            # The last field is every searched option's [candidate, score], so a
            # loader can weigh a label by how clearly the search preferred it.
            env.calls.append(['label', int(best), int(gap_bin(gap_for(best))), graph.candidates[best].kind, len(options),
                              [[int(i), float(sc)] for sc, _, i in scores]] + ([futures] if futures else []))
            move = options[0][0] if play == 'bc' else best
            env.step(graph_action(graph, graph.candidates[move]), observe=False)
            finish(env, graph, move, gap_for, st, max_ms)
        return dict(seed=seed, preset=preset, deliveries=lib.csim_deliveries(w), time_ms=lib.csim_time_ms(w),
                    game_over=bool(lib.csim_game_over(w)), K=K, H=H, M=M, play=play, calls=env.calls)
    finally:
        raw.close()

def work(args):
    ck, seed, K, H, max_ms, out = args
    path = f'{out}/seed{seed}.json.gz'
    if os.path.exists(path): return seed, None
    torch.set_num_threads(1)
    from rl.training import load_policy
    p, m = load_policy(ck)
    player = load_policy(os.environ['PLAYER'])[0] if os.environ.get('PLAYER') else None
    t = time.perf_counter()
    game = play_and_log(p, seed, m['rules_preset'], max_ms, K, H, os.environ.get('PLAY', 'search'), player)
    game['checkpoint'] = ck; game['wall_s'] = time.perf_counter() - t
    if player is not None: game['player'] = os.environ['PLAYER']
    with gzip.open(path + '.tmp', 'wt') as fh: json.dump(game, fh)
    os.replace(path + '.tmp', path)
    print(f'seed {seed}: {game["deliveries"]} deliveries in {game["time_ms"]/1000:.0f}s, {sum(1 for c in game["calls"] if c[0]=="label")} labels, wall {game["wall_s"]:.0f}s', flush=True)
    return seed, game['deliveries']

if __name__ == '__main__':
    ck, out = sys.argv[1], sys.argv[2]
    K, H, max_ms = int(os.environ.get('K', 4)), int(os.environ.get('H', 60000)), int(os.environ.get('MAXMS', 3600000))
    seeds = [int(s) for s in os.environ['SEEDS'].split(',')]
    os.makedirs(out, exist_ok=True)
    with mp.get_context('fork').Pool(int(os.environ.get('PROCS', 8))) as pool:
        for _ in pool.imap_unordered(work, [(ck, s, K, H, max_ms, out) for s in seeds]): pass
