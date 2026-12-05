"""Rebuild Samples from a search log by replay, and check the replay is exact."""
import sys, os, json, gzip
sys.path[:0] = [os.getcwd(), os.getcwd() + '/src', os.getcwd() + '/csim']
def samples_from_log(path, check=True):
    import csim_rollout
    from rl.training import Sample
    g = json.load(gzip.open(path, 'rt'))
    env = csim_rollout.open_env(g['preset']); env.reset(g['seed'])
    out = []; pending = None
    try:
        for c in g['calls']:
            if c[0] == 'label':
                graph = env.graph(); graph.candidates = ()
                out.append(Sample(graph=graph, label=c[1], gap=c[2], kind=c[3], verification='search', sample_id=f"search:{g['seed']}:{len(out)}"))
            elif c[0] == 's': env.step(c[1], observe=False)
            else: env.coast(c[1], c[2])
        if check and env.lib.csim_deliveries(env.world) != g['deliveries']:
            raise RuntimeError(f"{path}: replay ended at {env.lib.csim_deliveries(env.world)} deliveries, log says {g['deliveries']}")
        return out
    finally:
        env.close()
if __name__ == '__main__':
    s = samples_from_log(sys.argv[1]); print(len(s), 'samples, replay exact; kinds', __import__('collections').Counter(x.kind for x in s).most_common(6))
