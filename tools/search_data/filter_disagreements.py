"""Copy search logs keeping only labels where the search overrode BC's top choice.

Usage: python tools/search_data/filter_disagreements.py CHECKPOINT IN_DIR OUT_DIR

Every step/coast call is kept, so each copy replays to the same game and the
loader's delivery check still holds; only ``label`` entries are dropped. A
label is kept when CHECKPOINT (the policy that ran inside the search) does not
rank the searched choice first, and an agreeing label is kept with probability
KEEP_AGREE (env, default 0), drawn from a hash of the game and label so the
choice is the same on every run.
"""
import gzip, hashlib, json, multiprocessing as mp, os, sys
from pathlib import Path
sys.path[:0] = [os.getcwd(), os.getcwd() + '/src', os.getcwd() + '/csim']


def job(args):
    ck, src, dst, keep_agree = args
    import torch
    torch.set_num_threads(1)
    from rl.grpo_rollout import load_csim
    from rl.model import collate
    from rl.training import load_policy
    policy, _ = load_policy(ck)
    game = json.loads(gzip.decompress(Path(src).read_bytes()))
    env = load_csim().open_env(game['preset'])
    env.reset(game['seed'])
    kept, total, calls = 0, 0, []
    try:
        for call in game['calls']:
            if call[0] == 'label':
                total += 1
                with torch.no_grad():
                    top = int(policy(collate([env.graph()]))['logits'].flatten().argmax())
                draw = int(hashlib.sha256(f"{game['seed']}:{total}".encode()).hexdigest()[:8], 16) / 2**32
                if top != call[1] or draw < keep_agree:
                    calls.append(call); kept += 1
                continue
            calls.append(call)
            if call[0] == 's':
                env.step(call[1], observe=False)
            else:
                env.coast(call[1], call[2])
    finally:
        env.close()
    game['calls'] = calls
    game['filter'] = {'kept': 'disagreements', 'keep_agree': keep_agree, 'checkpoint': ck, 'labels_in': total}
    tmp = Path(dst).with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(game).encode()))
    tmp.replace(dst)
    return kept, total


if __name__ == '__main__':
    ck, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    dst.mkdir(parents=True, exist_ok=True)
    paths = sorted(src.glob('seed*.json.gz'))
    with mp.get_context('spawn').Pool(int(os.environ.get('PROCS', 8))) as pool:
        keep_agree = float(os.environ.get('KEEP_AGREE', 0))
        res = pool.map(job, [(ck, str(p), str(dst / p.name), keep_agree) for p in paths])
    kept, total = sum(r[0] for r in res), sum(r[1] for r in res)
    print(f'{len(paths)} games: kept {kept} of {total} labels ({kept / total:.1%})')
