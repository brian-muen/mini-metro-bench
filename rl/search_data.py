"""BC samples from lookahead-search games logged on the C game (expert iteration).

``tools/search_data/gen_search_data.py`` saves each game as the exact sequence of
``CsimEnv.step`` / ``CsimEnv.coast`` calls on the real (unforked) world, with a
``label`` entry before every decision: the chosen candidate index, its gap bin and
its kind. The C game is deterministic, so replaying the calls rebuilds every
decision's graph exactly; the replay must also end on the logged delivery count.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import multiprocessing
import pickle
from pathlib import Path
from typing import List, Sequence, Tuple


def _soft_label(call):
    """Soft targets from a multi-future label (SOFT_TAU env > 0 turns them on).

    Each searched option's target is softmax(mean future score / tau). The hard
    label is kept only when it beat BC's own move (the first option) in every
    future; other multi-future labels train on the soft targets alone."""
    import math, os

    tau = float(os.environ.get("SOFT_TAU", "0"))
    if tau <= 0 or len(call) < 7:
        return (), True
    futures = [(int(i), sum(v) / len(v), v) for i, v in call[6]]
    top = max(m for _, m, _ in futures)
    weights = [math.exp((m - top) / tau) for _, m, _ in futures]
    total = sum(weights)
    soft = tuple((i, w / total) for (i, _, _), w in zip(futures, weights))
    first = futures[0][2]
    label = dict((i, v) for i, _, v in futures)[int(call[1])]
    hard = int(call[1]) != futures[0][0] and all(b > a for a, b in zip(first, label))
    return soft, hard


def samples_from_log(path: str):
    from rl.grpo_rollout import load_csim
    from rl.model import compact_graph
    from rl.training import Sample

    game = json.loads(gzip.decompress(Path(path).read_bytes()))
    env = load_csim().open_env(game["preset"])
    env.reset(game["seed"])
    samples = []
    try:
        for call in game["calls"]:
            if call[0] == "label":
                graph = env.graph()
                if not 0 <= call[1] < len(graph.candidates):
                    raise ValueError(f"{path}: label {call[1]} is not a candidate")
                graph.candidates = ()
                soft, hard = _soft_label(call)
                samples.append(
                    Sample(
                        graph=compact_graph(graph),
                        label=int(call[1]),
                        gap=int(call[2]),
                        kind=call[3],
                        verification="search",
                        sample_id=f"search:{Path(path).parent.name}:{game['seed']}:{len(samples)}",
                        soft=soft,
                        hard=hard,
                        score=float(game["deliveries"]),
                    )
                )
            elif call[0] == "s":
                env.step(call[1], observe=False)
            elif call[0] == "c":
                env.coast(call[1], call[2])
            else:
                raise ValueError(f"{path}: unknown call {call[0]!r}")
        replayed = env.lib.csim_deliveries(env.world)
    finally:
        env.close()
    if replayed != game["deliveries"]:
        raise ValueError(
            f"{path}: replay ended at {replayed} deliveries, the log says "
            f"{game['deliveries']}; the C game changed since it was logged"
        )
    return samples


def _job(path: str) -> bytes:
    import torch

    torch.set_num_threads(1)
    return pickle.dumps(samples_from_log(path), protocol=5)


def load_search_samples(
    folders: Sequence[Path], preset: str, workers: int | None = None
) -> Tuple[list, str, int]:
    """(samples, sha256 over the logs, game count) for every log in ``folders``."""

    paths: List[Path] = sorted(
        p for folder in folders for p in Path(folder).glob("seed*.json.gz")
    )
    if not paths:
        raise ValueError(f"no seed*.json.gz search logs in {list(map(str, folders))}")
    digests = []
    for path in paths:
        data = path.read_bytes()
        game = json.loads(gzip.decompress(data))
        if game["preset"] != preset:
            raise ValueError(
                f"{path} was played on {game['preset']!r}, the corpus is {preset!r}"
            )
        if game["seed"] % 10 >= 8:
            raise ValueError(
                f"{path}: seed {game['seed']} is in a validation/test seed group"
            )
        digests.append((path.name, hashlib.sha256(data).hexdigest()))
    count = min(len(paths), workers or multiprocessing.cpu_count() or 1)
    with multiprocessing.get_context("spawn").Pool(count) as pool:
        # imap hands back one game at a time, so each pickled blob is freed
        # as soon as it is unpacked instead of all of them sitting in memory.
        samples = []
        for data in pool.imap(_job, [str(p) for p in paths]):
            samples.extend(pickle.loads(data))
            del data
    digest = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
    return samples, digest, len(paths)
