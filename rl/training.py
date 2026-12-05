"""Behaviour cloning for the scored-edit policy on ``--edit-actions`` corpora.

A corpus is the folder ``scripts/export_dataset.py --edit-actions`` writes:
``manifest.json`` plus one v3 JSON-lines file per admitted run. Splits come from the
manifest's seed groups (seed modulo 10: 0-7 train, 8 validation, 9 test), so every
edit of one game stays in one split. Several corpus folders can be combined (for
example parts exported in parallel) when they share a rules preset and no record.
The test split is loaded but never used for model selection.

Training minimises ``edit_policy.bc_loss`` (expert edit cross-entropy plus the gap
bin). After each epoch it reports validation top-1 and top-5 edit accuracy, gap
accuracy, top-1 by edit kind, and the accuracy a uniform guess would get, then saves
``last.pt`` and, when validation top-1 improves, ``best.pt``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import queue
import shutil
import threading
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import torch

from rl.edit_dataset import EDIT_DATASET_SCHEMA
from rl.graph import GAP_BIN_EDGES_MS, EditGraph, build_graph, gap_bin
from rl.model import (
    EditPolicy,
    bc_loss,
    collate,
    compact_graph,
    label_index,
    log_softmax_per_graph,
)

SPLITS = ("train", "validation", "test")
# v2: wait candidate; v3: move_train candidates (source-line slot, train scalars)
CHECKPOINT_FORMAT = "mini-metro-edit-policy-checkpoint-v3"
_PARALLEL_LOAD_MIN_BYTES = 512 * 1024


def resolve_bc_device(name: str = "auto") -> torch.device:
    """Resolve BC training device: auto (cuda > cpu), cpu, mps, or cuda[:idx].

    ``auto`` keeps Apple Silicon on CPU because variable-size graph batches
    trigger per-shape Metal graph recompilation on MPS. Pass ``mps`` explicitly
    to opt in.
    """

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    try:
        device = torch.device(name)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            f"device {name!r} is invalid; use auto, cpu, mps, or cuda[:index]"
        ) from error
    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError(
            f"device {name!r} is unsupported; use auto, cpu, mps, or cuda[:index]"
        )
    if device.type == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("device 'mps' requested, but MPS is not available")
    elif device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"device {name!r} requested, but CUDA is not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(
                f"device {name!r} has no GPU; available indices are 0..{torch.cuda.device_count() - 1}"
            )
    return device


def _samples_job(job: tuple[str, bool]) -> bytes:
    torch.set_num_threads(1)
    path_str, exact_only = job
    path = Path(path_str)
    # Plain pickle bytes avoid per-tensor shared-memory file descriptors across workers.
    return pickle.dumps(_samples(path.read_bytes(), path, exact_only), protocol=5)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 64
    layers: int = 3
    seed: int = 0
    exact_only: bool = False
    dropout: float = 0.0
    lr_schedule: str = "constant"
    warmup_epochs: int = 0
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 0.0
    ema_decay: float = 0.0
    soft_weight: float = 0.0
    # Transformer blocks over every station, line and the global token, after the
    # graph layers. 0 = the plain graph network (all older checkpoints).
    attention_layers: int = 0
    # "adamw" (all older checkpoints) or "muon": rl.muon_adam.MuonAdam, Muon on
    # linear weights with decoupled weight_decay, AdamW (no decay) on the rest.
    optimizer: str = "adamw"
    # Return-conditioned BC: feed each sample's game score to the policy.
    condition_return: bool = False
    # "dihedral": each training sample's station (x, y) gets a random one of the 8
    # rotations/reflections of its bounding box. Every other feature (distances,
    # detours, nearest-neighbour edges) is already invariant, so this multiplies
    # the spatial examples without changing what the state means.
    augment: str = "none"


def _validate_train_config(config: TrainConfig) -> None:
    if not (0.0 <= config.dropout < 1.0):
        raise ValueError(f"dropout must be in [0, 1), got {config.dropout!r}")
    if config.lr_schedule not in ("constant", "cosine"):
        raise ValueError(
            f"lr_schedule must be 'constant' or 'cosine', got {config.lr_schedule!r}"
        )
    if config.warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {config.warmup_epochs!r}")
    if not (0.0 <= config.min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {config.min_lr_ratio!r}")
    if not math.isfinite(config.max_grad_norm) or config.max_grad_norm < 0.0:
        raise ValueError(
            f"max_grad_norm must be finite and >= 0, got {config.max_grad_norm!r}"
        )
    if not (0.0 <= config.ema_decay < 1.0):
        raise ValueError(f"ema_decay must be in [0, 1), got {config.ema_decay!r}")
    if config.augment not in ("none", "dihedral"):
        raise ValueError(f"augment must be 'none' or 'dihedral', got {config.augment!r}")


def _scheduled_lr(config: TrainConfig, epoch: int) -> float:
    base = config.learning_rate
    if config.warmup_epochs > 0 and epoch <= config.warmup_epochs:
        return base * (epoch / config.warmup_epochs)
    if config.lr_schedule == "constant":
        return base
    decay_epochs = max(1, config.epochs - config.warmup_epochs)
    progress = min(
        1.0, max(0.0, (epoch - config.warmup_epochs - 1) / max(1, decay_epochs - 1))
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * (config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine)


def _copy_atomic(src: Path, dst: Path) -> None:
    pending = dst.with_suffix(".pending")
    shutil.copyfile(src, pending)
    pending.replace(dst)


@dataclass
class Sample:
    graph: EditGraph
    label: int
    gap: int
    kind: str
    verification: str
    sample_id: str
    # Search samples may carry soft targets over the searched options:
    # ((candidate index, target probability), ...). ``hard`` False drops the
    # cross-entropy on ``label`` and trains only toward the soft targets.
    soft: tuple = ()
    hard: bool = True
    # Final deliveries of the game this sample came from (return conditioning).
    score: float = 0.0


@dataclass
class Corpus:
    splits: Dict[str, List[Sample]]
    rules_preset: str
    digest: str  # sha256 over every admitted sample file, in a fixed order
    runs: int


def load_corpus(
    folders: Sequence[Path],
    *,
    exact_only: bool = False,
    workers: int | None = None,
) -> Corpus:
    """Samples by split from one or more edit corpora; refuses mixed or bad input."""

    if not folders:
        raise ValueError("give at least one corpus folder")
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError(f"workers={workers!r} must be a positive integer or None")
    splits: Dict[str, List[Sample]] = {split: [] for split in SPLITS}
    presets, records, digests = set(), {}, []
    tasks: List[tuple[str, Path, bytes]] = []
    scores: List[float] = []
    total_bytes = 0
    for folder in folders:
        manifest = _manifest(Path(folder))
        presets.add(manifest["rules_preset"])
        for entry in manifest["runs"]:
            if "file" not in entry:
                continue  # skipped by the exporter; its reason is in the manifest
            path = Path(folder) / entry["file"]
            data = path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha != entry["samples_sha256"]:
                raise ValueError(
                    f"{path} does not match samples_sha256 in its manifest; the "
                    "file changed after export, so re-export the corpus"
                )
            record = entry["provenance"]["record_sha256"]
            if record in records:
                raise ValueError(
                    f"record {record[:12]} appears in both {records[record]} and "
                    f"{folder}; combine corpora exported from disjoint runs"
                )
            records[record] = folder
            digests.append((record, sha))
            split = entry["provenance"]["split"]
            tasks.append((split, path, data))
            scores.append(float(entry.get("deliveries") or 0))
            total_bytes += len(data)
    if len(presets) != 1:
        raise ValueError(
            f"corpora mix rules presets {sorted(presets)}; train one task at a time"
        )
    max_workers = (
        min(len(tasks), os.cpu_count() or 1)
        if workers is None
        else min(len(tasks), workers)
    )
    if max_workers > 1 and total_bytes >= _PARALLEL_LOAD_MIN_BYTES:
        # Longest files first to avoid tail stragglers; reassemble in original order.
        order = sorted(range(len(tasks)), key=lambda i: len(tasks[i][2]), reverse=True)
        jobs = [(str(tasks[i][1]), exact_only) for i in order]
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            loaded: Dict[int, bytes] = dict(zip(order, pool.map(_samples_job, jobs)))
        for index, (split, _path, _data) in enumerate(tasks):
            part = pickle.loads(loaded[index])
            for s in part:
                s.score = scores[index]
            splits[split] += part
    else:
        for index, (split, path, data) in enumerate(tasks):
            part = _samples(data, path, exact_only)
            for s in part:
                s.score = scores[index]
            splits[split] += part
    digest = hashlib.sha256(json.dumps(sorted(digests)).encode()).hexdigest()
    return Corpus(splits, presets.pop(), digest, len(records))


def _manifest(folder: Path) -> Dict[str, Any]:
    path = folder / "manifest.json"
    if not path.exists():
        raise ValueError(
            f"{folder} has no manifest.json; pass a folder written by "
            "scripts/export_dataset.py --edit-actions"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest.get("edit_actions"):
        raise ValueError(
            f"{folder} is not an edit corpus (manifest edit_actions is not true); "
            "re-export it with --edit-actions"
        )
    if manifest.get("rules_preset") is None:
        raise ValueError(
            f"{folder} was exported without --rules-preset, so it may mix tasks; "
            "re-export it with --rules-preset"
        )
    return manifest


def _samples(data: bytes, path: Path, exact_only: bool) -> List[Sample]:
    lines = data.decode("utf-8").splitlines()
    header = json.loads(lines[0])
    if header.get("schema") != EDIT_DATASET_SCHEMA:
        raise ValueError(
            f"{path} has schema {header.get('schema')!r}, expected "
            f"{EDIT_DATASET_SCHEMA!r}; older corpora lack wait (v3) or train-move (v4) "
            "labels, so re-export them with --edit-actions"
        )
    samples = []
    for line in lines[1:]:
        row = json.loads(line)
        if exact_only and row["verification"] != "exact":
            continue
        source = row.get("gap_source")
        # expert: a timing the expert chose; adapter: a default an adapter filled in;
        # inferred: reconstructed for a game logged without its tool calls. Only expert
        # (or a recorded row with no source) supervises the timing head.
        if source not in (None, "expert", "adapter", "inferred"):
            raise ValueError(
                f"{path}: gap_source {source!r} is unknown; use expert, adapter or inferred"
            )
        if source == "expert" and (
            type(row["gap_ms"]) is not int
            or row["gap_ms"] not in (*GAP_BIN_EDGES_MS, 60_000)
        ):
            raise ValueError(
                f"{path}: expert duration {row['gap_ms']!r} is invalid; "
                f"choose one of {(*GAP_BIN_EDGES_MS, 60_000)} milliseconds"
            )
        observed = source == "expert" or (
            source is None and row["verification"] != "relabel"
        )
        graph = build_graph(row["state"])
        label = label_index(graph, row["edit"])
        graph.candidates = ()
        samples.append(
            Sample(
                graph=compact_graph(graph),
                label=label,
                gap=gap_bin(row["gap_ms"]) if observed else -100,
                kind=row["edit"]["kind"],
                verification=row["verification"],
                sample_id=row["sample_id"],
            )
        )
    return samples


def dihedral(graph: EditGraph, code: int) -> EditGraph:
    """``graph`` with station (x, y) (feature columns 0, 1) mapped by one of the 8
    symmetries of its bounding box: bit 0 flips x, bit 1 flips y, bit 2 swaps axes."""

    if code == 0:
        return graph
    stations = graph.stations.clone()
    x, y = stations[:, 0].clone(), stations[:, 1].clone()
    if code & 1:
        x = x.max() - x
    if code & 2:
        y = y.max() - y
    if code & 4:
        x, y = y, x
    stations[:, 0], stations[:, 1] = x, y
    return dataclasses.replace(graph, stations=stations)


def _batches(samples: List[Sample], size: int, generator=None, weights=None, augment="none"):
    order = (
        torch.randperm(len(samples), generator=generator).tolist()
        if generator is not None
        else range(len(samples))
    )
    if weights is not None:
        order = torch.multinomial(
            torch.as_tensor(weights, dtype=torch.double),
            len(samples),
            replacement=True,
            generator=generator,
        ).tolist()
    order = list(order)
    for start in range(0, len(order), size):
        chunk = [samples[i] for i in order[start : start + size]]
        graphs = [s.graph for s in chunk]
        if augment == "dihedral":
            codes = torch.randint(0, 8, (len(graphs),), generator=generator).tolist()
            graphs = [dihedral(g, c) for g, c in zip(graphs, codes)]
        yield (
            collate(graphs),
            torch.tensor([s.label for s in chunk]),
            torch.tensor([s.gap for s in chunk]),
            chunk,
        )


def _soft_targets(chunk, batch, device):
    """Row indices, sample ids, target probabilities and the hard-label mask."""
    rows, seg, prob = [], [], []
    for i, sample in enumerate(chunk):
        for index, p in sample.soft:
            rows.append(index); seg.append(i); prob.append(p)
    hard = torch.tensor([s.hard for s in chunk], dtype=torch.bool)
    if not rows:
        return None if bool(hard.all()) else (None, None, None, hard.to(device))
    seg_t = torch.tensor(seg, dtype=torch.long)
    offsets = batch.candidate_offset.to("cpu")
    return (
        (offsets[seg_t] + torch.tensor(rows, dtype=torch.long)).to(device),
        seg_t.to(device),
        torch.tensor(prob, dtype=torch.float32).to(device),
        hard.to(device),
    )


def _prefetched(batches, depth: int = 3, pin: bool = False):
    """Yield ``batches`` while a background thread builds the next ones.

    Collation is CPU work and the step is GPU work; overlapping them keeps the
    GPU fed. The order, and every random draw ``batches`` makes, is unchanged
    because only the one thread ever advances the generator.
    """

    slots: queue.Queue = queue.Queue(maxsize=depth)
    done = object()
    stop = threading.Event()

    def fill():
        try:
            for item in batches:
                if pin:
                    batch, labels, gaps, chunk = item
                    item = (batch.pin_memory(), labels.pin_memory(), gaps.pin_memory(), chunk)
                while not stop.is_set():
                    try:
                        slots.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            slots.put(done)
        except BaseException as error:  # surfaced in the consumer
            slots.put(error)

    worker = threading.Thread(target=fill, daemon=True)
    worker.start()
    try:
        while True:
            item = slots.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        worker.join()


@torch.no_grad()
def evaluate(
    policy: EditPolicy, samples: List[Sample], batch_size: int = 64
) -> Dict[str, Any]:
    """Accuracy metrics on ``samples`` (an empty list gives ``samples: 0``)."""

    if not samples:
        return {"samples": 0}
    policy.eval()
    device = next(policy.parameters()).device
    totals = Counter()
    by_kind: Dict[str, Counter] = defaultdict(Counter)
    for batch, labels, gaps, chunk in _batches(samples, batch_size):
        if device.type != "cpu":
            batch = batch.to(device)
            labels = labels.to(device)
            gaps = gaps.to(device)
        output = policy(batch)
        log_probs = log_softmax_per_graph(
            output["logits"], batch.candidate_graph, batch.graphs
        )
        chosen = batch.candidate_offset + labels
        gap_logits = policy.gap_logits(output, batch, chosen)
        totals["loss"] += float(-log_probs[chosen].sum())
        observed = gaps != -100
        totals["gap_samples"] += int(observed.sum())
        totals["gap_correct"] += int(((gap_logits.argmax(-1) == gaps) & observed).sum())
        chosen_scores = log_probs[chosen]
        higher = (log_probs > chosen_scores[batch.candidate_graph]).long()
        ranks = torch.zeros(batch.graphs, dtype=torch.long, device=device).index_add_(
            0, batch.candidate_graph, higher
        )
        counts = torch.zeros(batch.graphs, dtype=torch.long, device=device).index_add_(
            0, batch.candidate_graph, torch.ones_like(batch.candidate_graph)
        )
        for sample, rank, count in zip(chunk, ranks.tolist(), counts.tolist()):
            totals["top1"] += rank == 0
            totals["top5"] += rank < 5
            totals["uniform"] += 1.0 / count
            by_kind[sample.kind]["n"] += 1
            by_kind[sample.kind]["top1"] += rank == 0
    n = len(samples)
    return {
        "samples": n,
        "edit_loss": totals["loss"] / n,
        "top1": totals["top1"] / n,
        "top5": totals["top5"] / n,
        "gap_samples": totals["gap_samples"],
        "gap_accuracy": (
            totals["gap_correct"] / totals["gap_samples"]
            if totals["gap_samples"]
            else None
        ),
        "uniform_top1": totals["uniform"] / n,
        "top1_by_kind": {
            kind: {"samples": c["n"], "top1": c["top1"] / c["n"]}
            for kind, c in sorted(by_kind.items())
        },
    }


def train(
    corpus: Corpus,
    config: TrainConfig,
    out: Path,
    log: Callable[[str], None] = print,
    *,
    sampling_weights: Sequence[float] | None = None,
    final_validation_only: bool = False,
    device: str = "cpu",
    save_every: int = 0,
    init: Path | None = None,
) -> Dict[str, Any]:
    """Train, write ``metrics.jsonl``, ``last.pt`` and ``best.pt`` under ``out``.

    ``init`` starts from a checkpoint's weights instead of a fresh draw; its
    width and depth must match ``config`` and its rules preset the corpus's.
    """

    _validate_train_config(config)
    if save_every < 0:
        raise ValueError(f"save_every must be >= 0, got {save_every!r}")
    train_samples = corpus.splits["train"]
    val_samples = corpus.splits["validation"]
    if not train_samples:
        raise ValueError("the corpus has no training samples (seed groups 0-7)")
    if not val_samples:
        raise ValueError(
            "the corpus has no validation samples (seed group 8: seeds 8, 18, ...); "
            "collect a seed in that group so model selection is not done on training data"
        )
    if sampling_weights is not None and (
        len(sampling_weights) != len(train_samples)
        or any(not math.isfinite(w) or w <= 0 for w in sampling_weights)
    ):
        raise ValueError(
            f"sampling weights must contain {len(train_samples)} finite positive values, one per training sample; received {sampling_weights!r}"
        )
    target_device = resolve_bc_device(device)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    policy = EditPolicy(
        hidden=config.hidden,
        layers=config.layers,
        dropout=config.dropout,
        attention_layers=config.attention_layers,
        condition=config.condition_return,
    ).to(target_device)
    if init is not None:
        start, meta = load_policy(Path(init))
        init_shape = (
            meta["config"].hidden,
            meta["config"].layers,
            meta["config"].attention_layers,
        )
        run_shape = (config.hidden, config.layers, config.attention_layers)
        if init_shape != run_shape:
            raise ValueError(
                f"--init {init} is hidden/layers/attention_layers {init_shape}; "
                f"this run is {run_shape}"
            )
        if meta["rules_preset"] != corpus.rules_preset:
            raise ValueError(
                f"--init {init} was trained on {meta['rules_preset']!r}, the corpus is "
                f"{corpus.rules_preset!r}"
            )
        policy.load_state_dict(start.state_dict())
    ema_policy: EditPolicy | None = None
    if config.ema_decay > 0.0:
        ema_policy = EditPolicy(
            hidden=config.hidden,
            layers=config.layers,
            dropout=0.0,
            attention_layers=config.attention_layers,
            condition=config.condition_return,
        ).to(target_device)
        ema_policy.load_state_dict(policy.state_dict())
        ema_policy.requires_grad_(False)
        ema_policy.eval()
        ema_params = list(ema_policy.parameters())
        live_params = [p.detach() for p in policy.parameters()]
    if config.optimizer == "muon":
        from rl.muon_adam import MuonAdam

        optimiser = MuonAdam(policy, config.learning_rate, config.weight_decay)
    elif config.optimizer == "adamw":
        optimiser = torch.optim.AdamW(
            policy.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"optimizer must be 'adamw' or 'muon', got {config.optimizer!r}")
    best: Dict[str, Any] | None = None
    best_ema: Dict[str, Any] | None = None
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, config.epochs + 1):
            lr = _scheduled_lr(config, epoch)
            for group in optimiser.param_groups:
                group["lr"] = lr
            policy.train()
            loss_sum = torch.zeros((), device=target_device)
            edit_sum = torch.zeros((), device=target_device)
            on_gpu = target_device.type == "cuda"
            for batch, labels, gaps, chunk in _prefetched(
                _batches(
                    train_samples, config.batch_size, generator, sampling_weights,
                    augment=config.augment,
                ),
                pin=on_gpu,
            ):
                if target_device.type != "cpu":
                    batch = batch.to(target_device, non_blocking=on_gpu)
                    if config.condition_return:
                        from rl.model import RETURN_SCALE

                        batch.condition = torch.tensor(
                            [s.score / RETURN_SCALE for s in chunk], device=target_device
                        )
                    labels = labels.to(target_device, non_blocking=on_gpu)
                    gaps = gaps.to(target_device, non_blocking=on_gpu)
                soft = (
                    _soft_targets(chunk, batch, target_device)
                    if config.soft_weight > 0
                    else None
                )
                losses = bc_loss(
                    policy, batch, labels, gaps, soft=soft, soft_weight=config.soft_weight
                )
                optimiser.zero_grad(set_to_none=True)
                losses["loss"].backward()
                if config.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        policy.parameters(), config.max_grad_norm
                    )
                optimiser.step()
                if ema_policy is not None:
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_params, live_params, 1.0 - config.ema_decay
                        )
                loss_sum = loss_sum + losses["loss"].detach() * len(chunk)
                edit_sum = edit_sum + losses["edit"].detach() * len(chunk)
            metrics = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": float(loss_sum) / len(train_samples),
                "train_edit_loss": float(edit_sum) / len(train_samples),
            }
            if not final_validation_only or epoch == config.epochs:
                metrics["validation"] = evaluate(policy, val_samples)
                if ema_policy is not None:
                    metrics["ema_validation"] = evaluate(ema_policy, val_samples)
            metrics["final_validation_only"] = final_validation_only
            metrics["sampling_with_replacement"] = sampling_weights is not None
            metrics_file.write(json.dumps(metrics) + "\n")
            metrics_file.flush()
            from rl.tracking import log_metrics

            log_metrics(metrics, epoch)
            save_checkpoint(out / "last.pt", policy, config, corpus, metrics)
            if save_every > 0 and epoch % save_every == 0:
                _copy_atomic(out / "last.pt", out / f"epoch-{epoch:03d}.pt")
            if ema_policy is not None:
                save_checkpoint(out / "ema.pt", ema_policy, config, corpus, metrics)
                if save_every > 0 and epoch % save_every == 0:
                    _copy_atomic(out / "ema.pt", out / f"ema-epoch-{epoch:03d}.pt")
            if "validation" not in metrics:
                log(
                    f"epoch {epoch:3d}  lr {lr:.2e}  train loss {metrics['train_loss']:.3f}"
                )
                continue
            val = metrics["validation"]
            improved = best is None or (val["top1"], -val["edit_loss"]) > (
                best["validation"]["top1"],
                -best["validation"]["edit_loss"],
            )
            if improved:
                best = metrics
                _copy_atomic(out / "last.pt", out / "best.pt")
            ema_note = ""
            if ema_policy is not None and "ema_validation" in metrics:
                ema_val = metrics["ema_validation"]
                ema_improved = best_ema is None or (
                    ema_val["top1"],
                    -ema_val["edit_loss"],
                ) > (
                    best_ema["ema_validation"]["top1"],
                    -best_ema["ema_validation"]["edit_loss"],
                )
                if ema_improved:
                    best_ema = metrics
                    _copy_atomic(out / "ema.pt", out / "ema_best.pt")
                ema_note = f"  ema top1 {ema_val['top1']:.3f}" + (
                    " *ema" if ema_improved else ""
                )
            gap_text = (
                f"{val['gap_accuracy']:.3f}"
                if val["gap_accuracy"] is not None
                else "n/a"
            )
            log(
                f"epoch {epoch:3d}  lr {lr:.2e}  train loss {metrics['train_loss']:.3f}  "
                f"val top1 {val['top1']:.3f}  top5 {val['top5']:.3f}  "
                f"gap {gap_text}  (uniform {val['uniform_top1']:.3f})"
                + ("  *best" if improved else "")
                + ema_note
            )
    from rl.tracking import log_summary

    log_summary(
        {"selection": {"epoch": best["epoch"], "validation": best["validation"]}}
    )
    return {"best": best, "last": metrics}


def save_checkpoint(
    path: Path,
    policy: EditPolicy,
    config: TrainConfig,
    corpus: Corpus,
    metrics: Dict[str, Any],
) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "state_dict": {
            key: value.detach().cpu() for key, value in policy.state_dict().items()
        },
        "config": json.dumps(asdict(config)),
        "rules_preset": corpus.rules_preset,
        "corpus_digest": corpus.digest,
        "metrics": json.dumps(metrics),
    }
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def load_policy(path: Path) -> tuple[EditPolicy, Dict[str, Any]]:
    """(policy in eval mode, metadata) from a checkpoint ``train`` wrote."""

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"{path} is not an edit-policy checkpoint (format "
            f"{payload.get('format')!r}, expected {CHECKPOINT_FORMAT!r})"
        )
    config = TrainConfig(**json.loads(payload["config"]))
    policy = EditPolicy(
        hidden=config.hidden,
        layers=config.layers,
        attention_layers=config.attention_layers,
        condition=getattr(config, "condition_return", False),
    )
    policy.load_state_dict(payload["state_dict"])
    if getattr(config, "condition_return", False) and os.environ.get("CONDITION_TARGET"):
        # Play as a game of this many deliveries (return-conditioned BC).
        from rl.model import RETURN_SCALE

        policy.target_return.fill_(float(os.environ["CONDITION_TARGET"]) / RETURN_SCALE)
    policy.eval()
    metadata = {
        "config": config,
        "rules_preset": payload["rules_preset"],
        "corpus_digest": payload["corpus_digest"],
        "metrics": json.loads(payload["metrics"]),
    }
    return policy, metadata


def describe_corpus(corpus: Corpus) -> str:
    parts = []
    for split in SPLITS:
        samples = corpus.splits[split]
        exact = sum(s.verification == "exact" for s in samples)
        parts.append(f"{split} {len(samples)} ({exact} exact)")
    mean = sum(s.graph.candidate_kind.shape[0] for s in corpus.splits["train"]) / max(
        1, len(corpus.splits["train"])
    )
    return (
        f"{corpus.runs} runs on {corpus.rules_preset}: "
        + ", ".join(parts)
        + f"; mean {math.floor(mean)} candidates per training state"
    )
