"""Copy search logs keeping labels the search chose by a clear margin.

Usage: python tools/search_data/filter_margin.py IN_DIR OUT_DIR

Needs logs whose labels carry every option's [candidate, score] (the last
field). The first listed option is BC's own top accepted move. A label is kept
when the search beat that move by at least MARGIN deliveries (env, default 5),
or, when they agree, with probability KEEP_AGREE (env, default 0.5) from a hash
of the game and label. Labels with one option (nothing searched) are dropped.
Step/coast calls are all kept, so every copy replays to the same game.
"""
import gzip, hashlib, json, os, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
margin, keep_agree = float(os.environ.get('MARGIN', 5)), float(os.environ.get('KEEP_AGREE', 0.5))
dst.mkdir(parents=True, exist_ok=True)
stats = dict(total=0, kept_margin=0, kept_agree=0, avoid_death=0)
for path in sorted(src.glob('seed*.json.gz')):
    game = json.loads(gzip.decompress(path.read_bytes()))
    calls, n = [], 0
    for call in game['calls']:
        if call[0] != 'label':
            calls.append(call); continue
        n += 1; stats['total'] += 1
        options = call[5] if len(call) > 5 else []
        if len(options) < 2:
            continue
        score = dict((i, s) for i, s in options)
        first = options[0][0]
        if call[1] != first:
            if score[call[1]] - score[first] >= margin:
                calls.append(call); stats['kept_margin'] += 1
                stats['avoid_death'] += score[first] < -5000 <= score[call[1]]
        else:
            draw = int(hashlib.sha256(f"{game['seed']}:{n}".encode()).hexdigest()[:8], 16) / 2**32
            if draw < keep_agree:
                calls.append(call); stats['kept_agree'] += 1
    game['calls'] = calls
    game['filter'] = {'kept': 'margin', 'margin': margin, 'keep_agree': keep_agree}
    tmp = (dst / path.name).with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(game).encode()))
    tmp.replace(dst / path.name)
print(stats)
