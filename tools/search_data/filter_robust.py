"""Copy multi-future search logs keeping labels that beat BC's move in every future.

Usage: python tools/search_data/filter_robust.py IN_DIR OUT_DIR [SEED_MAX]

Needs logs written with M>0 (each label ends with [[candidate, [score per
future]], ...]; the first option is BC's own top accepted move). A label that
differs from that move is kept when it scored higher in all M reseeded futures
and by at least MARGIN (env, default 0) on the mean; a label equal to BC's move
is kept with probability KEEP_AGREE (env, default 0.15). Only games with seed
< SEED_MAX are copied, so later seeds can serve as held-out positions.
"""
import gzip, hashlib, json, os, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
seed_max = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 62
margin, keep_agree = float(os.environ.get('MARGIN', 0)), float(os.environ.get('KEEP_AGREE', 0.15))
dst.mkdir(parents=True, exist_ok=True)
stats = dict(games=0, total=0, kept_robust=0, kept_agree=0)
for path in sorted(src.glob('seed*.json.gz')):
    game = json.loads(gzip.decompress(path.read_bytes()))
    if game['seed'] >= seed_max:
        continue
    stats['games'] += 1
    calls, n = [], 0
    for call in game['calls']:
        if call[0] != 'label':
            calls.append(call); continue
        n += 1; stats['total'] += 1
        if len(call) < 7:
            continue
        futures = dict((i, v) for i, v in call[6])
        first = call[6][0][0]
        if call[1] != first:
            diff = [b - a for a, b in zip(futures[first], futures[call[1]])]
            if all(d > 0 for d in diff) and sum(diff) / len(diff) >= margin:
                calls.append(call); stats['kept_robust'] += 1
        else:
            draw = int(hashlib.sha256(f"{game['seed']}:{n}".encode()).hexdigest()[:8], 16) / 2**32
            if draw < keep_agree:
                calls.append(call); stats['kept_agree'] += 1
    game['calls'] = calls
    game['filter'] = {'kept': 'robust', 'margin': margin, 'keep_agree': keep_agree}
    tmp = (dst / path.name).with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(game).encode()))
    tmp.replace(dst / path.name)
print(stats)
