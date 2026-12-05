"""Shared collection, provenance and validation selection for graph-policy RL."""

from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing
import pickle
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from rl.grpo_rollout import load_csim
from rl.learning import prepare_learner, resolve_device
from rl.muon_adam import build_optimizer, set_update_learning_rate
from rl.optimizer_resume import (
    align_metrics_log,
    load_resume,
    record_resume_continuation,
    write_resume,
)
from rl.play import play_game, policy_ranker
from rl.runtime_digest import runtime_digest
from rl.tracking import log_metrics, log_summary
from rl.training import load_policy


def training_map_seed(update, training_seeds):
    """Return the map for this update.

    The configured list is only the prefix. Later updates take the next seed
    in training groups 0–7, so a long run does not cycle a handful of maps.
    """

    if type(update) is not int or update < 1:
        raise ValueError(f"update {update!r} must be a positive integer")
    if update <= len(training_seeds):
        return training_seeds[update - 1]
    cursor = max(training_seeds)
    remaining = update - len(training_seeds)
    while remaining:
        cursor += 1
        if cursor % 10 < 8:
            remaining -= 1
    return cursor


def evaluate_checkpoint(job):
    """Use the unchanged greedy player for baseline and candidate deployment."""
    checkpoint, seed, horizon, record, *rest = job
    simulator = rest[0] if rest else "python"
    torch.set_num_threads(1)
    policy, meta = load_policy(Path(checkpoint))
    if simulator == "csim":
        result = load_csim().play_greedy(policy, seed, meta["rules_preset"], horizon)
        load_csim().write_summary(
            record,
            {
                "simulator": "csim",
                "format": "csim-summary-v1",
                **asdict(result),
            },
        )
        return asdict(result)
    if simulator != "python":
        raise ValueError(
            f"simulator {simulator!r} is not python or csim. "
            "python evaluates MiniMetroEnv; csim evaluates the C game."
        )
    result, env = play_game(
        policy_ranker(policy),
        seed,
        meta["rules_preset"],
        max_ms=horizon,
        meta={"driver": "on-policy:greedy-evaluation", "checkpoint": str(checkpoint)},
    )
    env.save(Path(record))
    return asdict(result)


def collection_metrics(rows):
    decisions = sum(row["decisions"] for row in rows)
    rejected = sum(row["rejected"] for row in rows)
    return {
        "games": len(rows),
        "mean_decisions": decisions / len(rows),
        "mean_simulated_minutes": sum(row["time_ms"] for row in rows)
        / (60000 * len(rows)),
        "rejected_proposals": rejected,
        "rejection_fraction": rejected / max(decisions, 1),
        **{
            f"{reason}_games": sum(row["termination"] == reason for row in rows)
            for reason in ("game_over", "time_cap", "decision_cap", "horizon")
        },
    }


def train_run(
    checkpoint,
    out,
    training_seeds,
    validation_seeds,
    config,
    *,
    algorithm,
    rollout_job,
    update_policy,
    write_checkpoint,
    use_reference,
    resume=False,
    optimizer_resume=False,
    reference_checkpoint=None,
    accept_source_change=False,
    prepare_group=None,
    simulator="python",
    from_scratch=False,
):
    if simulator not in ("python", "csim"):
        raise ValueError(
            f"simulator {simulator!r} is not python or csim. "
            "python plays MiniMetroEnv; csim plays the C game."
        )
    config.validate()
    learning_device = resolve_device(config.device)
    if (
        not training_seeds
        or len(set(training_seeds)) != len(training_seeds)
        or any(type(s) is not int or s < 0 or s % 10 >= 8 for s in training_seeds)
    ):
        raise ValueError(
            f"training seeds {training_seeds!r} must be distinct nonnegative seeds in groups 0-7"
        )
    if (
        not validation_seeds
        or len(set(validation_seeds)) != len(validation_seeds)
        or any(type(s) is not int or s < 0 or s % 10 != 8 for s in validation_seeds)
    ):
        raise ValueError(
            f"validation seeds {validation_seeds!r} must be distinct nonnegative group-8 seeds"
        )
    if resume and not optimizer_resume:
        raise ValueError(
            "optimizer resume is only available for PPO; GRPO still starts a fresh Adam and a fresh reference"
        )
    if from_scratch and resume:
        raise ValueError(
            "from_scratch starts a new Kaiming uniform policy. "
            "resume continues resume.pt. Pass only one of them."
        )
    if from_scratch and not optimizer_resume:
        raise ValueError(
            "from_scratch is only implemented for PPO. "
            "GRPO still starts from a behaviour-cloning checkpoint."
        )
    if resume:
        if not out.exists():
            raise ValueError(
                f"output {out} does not exist; resume continues a folder that already contains resume.pt. Start without --resume to create a new run."
            )
        if not out.is_dir():
            raise ValueError(
                f"output {out} is not a directory; resume continues the run folder that contains resume.pt"
            )
    elif checkpoint is None and not from_scratch:
        raise ValueError(
            "training needs a behaviour-cloning checkpoint unless resume=True. "
            "PPO can pass from_scratch=True to start from Kaiming uniform weights."
        )
    elif out.exists():
        raise ValueError(
            f"output {out} already exists; choose a fresh folder so runs cannot mix"
        )
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]

    source_digest = runtime_digest(root)

    def check_source():
        if runtime_digest(root) != source_digest:
            raise RuntimeError(
                "Policy/game source changed during the run; preserve the artifacts and start a fresh run after review"
            )

    if resume:
        saved = load_resume(
            out / "resume.pt",
            out=out,
            config=config,
            algorithm=algorithm,
            training_seeds=training_seeds,
            validation_seeds=validation_seeds,
            runtime_sha256=source_digest,
            accept_source_change=accept_source_change,
        )
        snapshot = out / "source.pt"
        policy, meta = load_policy(snapshot)
        try:
            policy.load_state_dict(saved["state_dict"])
        except RuntimeError as error:
            raise ValueError(
                f"resume.pt weights do not match the policy architecture in {snapshot} ({error}). Start a fresh run."
            ) from error
        try:
            optimiser = build_optimizer(
                policy, config.learning_rate, saved["optimizer"]
            )
        except (ValueError, RuntimeError, KeyError) as error:
            raise ValueError(
                f"resume.pt optimizer state does not match the policy in {snapshot} ({error}). The saved optimizer moments cannot be applied; start a fresh run."
            ) from error
        reference = None
        needs_reference = use_reference or getattr(config, "reference_kl_coef", 0) > 0
        if needs_reference:
            reference_path = out / "reference.pt"
            if not reference_path.is_file():
                raise ValueError(
                    f"{out} has no {reference_path.name}. Resume continues the frozen "
                    "reference saved at the start of the run; start a fresh run if "
                    "that file is missing."
                )
            reference, _ = load_policy(reference_path)
            reference.eval().requires_grad_(False)
        torch.set_rng_state(saved["torch_rng_state"])
        base = torch.load(snapshot, map_location="cpu", weights_only=True)
        manifest = json.loads((out / "run.json").read_text())
        manifest["best_update"] = saved["best_update"]
        manifest["best_validation_mean"] = saved["best_validation_mean"]
        manifest["resumed_from_update"] = saved["completed_update"]
        manifest["runtime_sha256"] = source_digest
        manifest["config"] = asdict(config)
        record_resume_continuation(out / "resume.pt", config, source_digest)
        best = saved["best_validation_mean"]
        start = saved["next_update"]
        (out / "records").mkdir(exist_ok=True)
    else:
        torch.manual_seed(config.seed)
        if from_scratch:
            if checkpoint is not None:
                raise ValueError(
                    "from_scratch builds a new EditPolicy and does not load a "
                    f"checkpoint. Omit {checkpoint}."
                )
            if use_reference or reference_checkpoint is not None:
                raise ValueError(
                    "a from-scratch policy has no behaviour-cloning actor to freeze. "
                    "Omit the reference KL, or start from a behaviour-cloning checkpoint."
                )
            from rl.kaiming_init import (
                INIT_NAME,
                scratch_rules_preset,
                write_kaiming_checkpoint,
            )

            out.mkdir(parents=True)
            snapshot = out / "source.pt"
            write_kaiming_checkpoint(
                snapshot,
                rules_preset=scratch_rules_preset(simulator),
                seed=config.seed,
            )
            initial_bytes = snapshot.read_bytes()
            policy, meta = load_policy(snapshot)
            reference = None
            reference_bytes = None
            initial_checkpoint = INIT_NAME
        elif reference_checkpoint is not None and use_reference:
            raise ValueError(
                "GRPO freezes a copy of its own initial checkpoint. "
                "Pass either use_reference or reference_checkpoint, not both."
            )
        else:
            initial_bytes = checkpoint.read_bytes()
            initial_checkpoint = str(Path(checkpoint).resolve())
            reference_bytes = None
        if not from_scratch and reference_checkpoint is not None:
            reference_path = Path(reference_checkpoint)
            if not reference_path.is_file():
                raise ValueError(
                    f"reference checkpoint {reference_path} is not a file; "
                    "pass the frozen pretrained policy"
                )
            from rl.ppo import assert_reference_actor

            policy, meta = load_policy(checkpoint)
            reference, reference_meta = load_policy(reference_path)
            if reference_meta["rules_preset"] != meta["rules_preset"]:
                raise ValueError(
                    f"reference rules preset {reference_meta['rules_preset']!r} "
                    f"does not match the training preset {meta['rules_preset']!r}. "
                    "Use a checkpoint from the same rules preset."
                )
            assert_reference_actor(policy, reference)
            reference.eval().requires_grad_(False)
            reference_bytes = reference_path.read_bytes()
            out.mkdir(parents=True)
            snapshot = out / "source.pt"
            snapshot.write_bytes(initial_bytes)
            (out / "reference.pt").write_bytes(reference_bytes)
        elif not from_scratch:
            out.mkdir(parents=True)
            snapshot = out / ("reference.pt" if use_reference else "source.pt")
            snapshot.write_bytes(initial_bytes)
            if use_reference and optimizer_resume:
                (out / "source.pt").write_bytes(initial_bytes)
            policy, meta = load_policy(snapshot)
            reference = (
                copy.deepcopy(policy).eval().requires_grad_(False)
                if use_reference
                else None
            )
        base = torch.load(snapshot, map_location="cpu", weights_only=True)
        optimiser = build_optimizer(policy, config.learning_rate)
        (out / "records").mkdir()
        manifest = {
            "algorithm": algorithm,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "runtime_sha256": source_digest,
            "config": asdict(config),
            "initial_checkpoint": initial_checkpoint,
            "initial_sha256": hashlib.sha256(initial_bytes).hexdigest(),
            "rules_preset": meta["rules_preset"],
            "training_seeds": training_seeds,
            "validation_seeds": validation_seeds,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "training_control": "single sampled joint proposal; pending shop mask; rejected proposal advances time",
            "evaluation_control": "unchanged greedy ranked BC player",
            "phase": "initializing",
        }
        if reference_checkpoint is not None:
            manifest["reference_checkpoint"] = str(Path(reference_checkpoint).resolve())
            manifest["reference_sha256"] = hashlib.sha256(reference_bytes).hexdigest()
        manifest["source_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True
            ).strip()
        )
        best = None
        start = 1

    def stamp_provenance():
        keys = [
            "algorithm",
            "source_commit",
            "source_dirty",
            "runtime_sha256",
            "initial_checkpoint",
            "initial_sha256",
            "training_seeds",
            "validation_seeds",
        ]
        if "reference_checkpoint" in manifest:
            keys.extend(("reference_checkpoint", "reference_sha256"))
        base["grpo_provenance" if use_reference else "ppo_provenance"] = json.dumps(
            {key: manifest[key] for key in keys},
            allow_nan=False,
        )

    prepare_learner(policy, reference, optimiser, learning_device)
    manifest["learning_device"] = str(learning_device)
    stamp_provenance()

    def status(phase, **fields):
        manifest.update(phase=phase, **fields)
        pending = out / "run.pending"
        pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        pending.replace(out / "run.json")
        print(phase, fields, flush=True)

    if not resume:
        write_checkpoint(out / "initial.pt", policy, base, config, {"update": 0})
        write_checkpoint(out / "best.pt", policy, base, config, {"update": 0})
        write_checkpoint(out / "last.pt", policy, base, config, {"update": 0})
        if optimizer_resume:
            (out / "selection-000.pt").write_bytes((out / "best.pt").read_bytes())
    try:
        with ProcessPoolExecutor(
            max_workers=config.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            horizon = int(getattr(config, "decisions_per_game", 0) or 0)
            slots = None
            if horizon:
                if simulator != "csim":
                    raise ValueError(
                        "decisions_per_game continues a C city inside its worker. "
                        "Pass simulator csim. The Python game is not kept open across updates."
                    )
                if config.workers != config.group_size:
                    raise ValueError(
                        f"decisions_per_game={horizon} uses one worker per city, "
                        f"but workers is {config.workers} and games per update is {config.group_size}. "
                        "Set them equal."
                    )
                from rl.horizon_slots import HorizonSlots

                slots = HorizonSlots(config.workers)

            def evaluation(path, label):
                jobs = [
                    (
                        str(path),
                        s,
                        config.validation_max_ms,
                        str(out / "records" / f"{label}-seed{s}.json"),
                        simulator,
                    )
                    for s in validation_seeds
                ]
                check_source()
                rows = list(pool.map(evaluate_checkpoint, jobs))
                check_source()
                (out / f"{label}.json").write_text(json.dumps(rows, indent=2) + "\n")
                return {
                    "mean_deliveries": sum(r["deliveries"] for r in rows) / len(rows),
                    "all_game_over": all(r["game_over"] for r in rows),
                    "games": len(rows),
                }

            if resume:
                align_metrics_log(
                    out / "metrics.jsonl",
                    saved["completed_update"],
                    saved["metrics_line"],
                )
                status(
                    "resuming",
                    next_update=start,
                    best_validation_mean=best,
                    best_update=manifest["best_update"],
                )
            else:
                status("baseline_evaluation")
                baseline = evaluation(out / "initial.pt", "baseline-validation")
                if not baseline["all_game_over"]:
                    raise RuntimeError(
                        "baseline validation was capped or stalled; increase --validation-max-minutes before selecting lifetime-score checkpoints"
                    )
                log_metrics({"baseline": baseline, "validation": baseline}, 0)
                best = baseline["mean_deliveries"]
                status(
                    "training",
                    baseline=baseline,
                    best_validation_mean=best,
                    best_update=0,
                )
            overlap = bool(getattr(config, "stale_overlap", False))
            if overlap and prepare_group is not None:
                raise ValueError(
                    "stale_overlap plays the next group during Adam and cannot "
                    "stream a PreparedGroup for the group being updated. Leave "
                    "the group whole, or set stale_overlap false."
                )

            def start_group(update, completed_update, *, reuse_snapshot):
                seed = training_map_seed(update, training_seeds)
                path = out / f"old-{update:03d}.pt"
                # A resumed overlap replays the checkpoint written before the
                # previous Adam step. Rewriting it would sample the new weights.
                reused = bool(reuse_snapshot and path.is_file())
                if not reused:
                    write_checkpoint(
                        path, policy, base, config, {"update": completed_update}
                    )
                jobs = [
                    (
                        str(path),
                        seed,
                        config.seed + (update - 1) * config.group_size + i,
                        config.max_ms,
                        config.max_decisions,
                        str(out / "records" / f"update{update}-member{i}.json"),
                        simulator,
                    )
                    for i in range(config.group_size)
                ]
                return (
                    seed,
                    [pool.submit(rollout_job, job) for job in jobs],
                    1 if reused else 0,
                )

            staged = None
            replay_file = bool(resume and overlap)

            def store_group(path, payloads):
                blob = pickle.dumps(payloads, protocol=5)
                temporary = path.with_name(path.name + ".pending")
                temporary.write_bytes(blob)
                temporary.replace(path)

            def release_trained_group(update):
                """Drop rollout copies resume will not read again.

                The group played during this Adam step stays as
                ``stale-{update+1}.pkl`` and ``old-{update+1}.pt``. Resume
                restores ``best.pt`` from ``selection-{best_update}.pt`` only.
                """

                for name in (
                    f"stale-{update:03d}.pkl",
                    f"stale-{update:03d}.pkl.pending",
                    f"old-{update:03d}.pt",
                ):
                    (out / name).unlink(missing_ok=True)
                keep = out / f"selection-{manifest['best_update']:03d}.pt"
                for path in out.glob("selection-*.pt"):
                    if path != keep:
                        path.unlink()

            horizon_next_seed = None
            try:
                with (out / "metrics.jsonl").open("a" if resume else "w") as stream:
                    for update in range(start, config.updates + 1):
                        check_source()
                        prepared = {}
                        next_futures = None
                        if slots is not None:
                            stale_path = out / f"stale-{update:03d}.pkl"
                            if staged is not None:
                                seed, payloads = staged
                                staged = None
                                stale_updates = 1
                            elif replay_file and stale_path.is_file():
                                seed = training_map_seed(update, training_seeds)
                                try:
                                    payloads = pickle.loads(stale_path.read_bytes())
                                except (pickle.UnpicklingError, EOFError) as error:
                                    raise ValueError(
                                        f"{stale_path} is not a saved PPO group ({error}). "
                                        "Start a fresh run, or delete that file only if this "
                                        "update should be played again."
                                    ) from error
                                if not isinstance(payloads, list) or not payloads:
                                    raise ValueError(
                                        f"{stale_path} does not contain a saved PPO group. "
                                        "Start a fresh run."
                                    )
                                replay_file = False
                                stale_updates = 1
                            else:
                                if slots.busy:
                                    payloads = slots.join()
                                    seed = training_map_seed(update, training_seeds)
                                    stale_updates = 1
                                else:
                                    seed = training_map_seed(update, training_seeds)
                                    path = out / f"old-{update:03d}.pt"
                                    write_checkpoint(
                                        path,
                                        policy,
                                        base,
                                        config,
                                        {"update": update - 1},
                                    )
                                    slots.start(
                                        path,
                                        horizon,
                                        seed,
                                        config.seed + (update - 1) * config.group_size,
                                        config.max_ms,
                                        meta["rules_preset"],
                                        getattr(config, "force_new_line_p", 0.0),
                                    )
                                    payloads = slots.join()
                                    stale_updates = 0
                            episodes = [pickle.loads(payload) for payload in payloads]
                            status(
                                "collecting_group",
                                update=update,
                                map_seed=seed,
                                decisions_per_game=horizon,
                            )
                            if overlap:
                                next_seed = training_map_seed(
                                    update + 1, training_seeds
                                )
                                next_path = out / f"old-{update + 1:03d}.pt"
                                write_checkpoint(
                                    next_path,
                                    policy,
                                    base,
                                    config,
                                    {"update": update - 1},
                                )
                                slots.start(
                                    next_path,
                                    horizon,
                                    next_seed,
                                    config.seed + update * config.group_size,
                                    config.max_ms,
                                    meta["rules_preset"],
                                    getattr(config, "force_new_line_p", 0.0),
                                )
                                horizon_next_seed = next_seed
                        elif overlap:
                            stale_path = out / f"stale-{update:03d}.pkl"
                            payloads = None
                            if staged is not None:
                                seed, payloads = staged
                                staged = None
                                stale_updates = 1
                            elif replay_file and stale_path.is_file():
                                seed = training_map_seed(update, training_seeds)
                                try:
                                    payloads = pickle.loads(stale_path.read_bytes())
                                except (pickle.UnpicklingError, EOFError) as error:
                                    raise ValueError(
                                        f"{stale_path} is not a saved PPO group ({error}). "
                                        "Start a fresh run, or delete that file only if this "
                                        "update should be played again."
                                    ) from error
                                if not isinstance(payloads, list) or not payloads:
                                    raise ValueError(
                                        f"{stale_path} does not contain a saved PPO group. "
                                        "Start a fresh run."
                                    )
                                replay_file = False
                                stale_updates = 1
                            else:
                                seed, futures, stale_updates = start_group(
                                    update, update - 1, reuse_snapshot=replay_file
                                )
                                replay_file = False
                                payloads = [item.result() for item in futures]
                            status("collecting_group", update=update, map_seed=seed)
                            episodes = [pickle.loads(payload) for payload in payloads]
                            # Also on the last requested update, so a later --updates
                            # trains this group instead of sampling the new weights.
                            next_seed, next_futures, _ignored = start_group(
                                update + 1, update - 1, reuse_snapshot=False
                            )
                        else:
                            seed = training_map_seed(update, training_seeds)
                            old_path = out / f"old-{update:03d}.pt"
                            write_checkpoint(
                                old_path, policy, base, config, {"update": update - 1}
                            )
                            status("collecting_group", update=update, map_seed=seed)
                            jobs = [
                                (
                                    str(old_path),
                                    seed,
                                    config.seed + (update - 1) * config.group_size + i,
                                    config.max_ms,
                                    config.max_decisions,
                                    str(
                                        out
                                        / "records"
                                        / f"update{update}-member{i}.json"
                                    ),
                                    simulator,
                                )
                                for i in range(config.group_size)
                            ]
                            if prepare_group is None:
                                episodes = [
                                    pickle.loads(payload)
                                    for payload in pool.map(rollout_job, jobs)
                                ]
                            else:
                                # Results arrive in job order; each finished game lets
                                # the waiting parent prepare more learning batches.
                                group = prepare_group(reference, config, len(jobs))
                                for payload in pool.map(rollout_job, jobs):
                                    group.add(pickle.loads(payload))
                                episodes = group.episodes
                                prepared = {"prepared": group}
                            stale_updates = 0
                        check_source()
                        summaries = [e.summary() for e in episodes]
                        (out / f"group-{update:03d}.json").write_text(
                            json.dumps(summaries, indent=2) + "\n"
                        )
                        status(
                            "updating",
                            update=update,
                            rewards=[e.summary()["deliveries"] for e in episodes],
                        )
                        learning_rate = set_update_learning_rate(
                            optimiser,
                            config.learning_rate,
                            update,
                            config.updates,
                            getattr(config, "lr_schedule", "cosine"),
                            getattr(config, "lr_warmup_frac", 0.0),
                            getattr(config, "lr_decay_frac", 0.2),
                        )
                        metrics = {
                            "update": update,
                            "map_seed": seed,
                            "learning_rate": learning_rate,
                            "rollout": collection_metrics(summaries),
                            **(
                                {
                                    "decisions_per_game": horizon,
                                    "horizon_decisions": sum(
                                        row["decisions"] for row in summaries
                                    ),
                                }
                                if slots is not None
                                else {}
                            ),
                            **({"stale_updates": stale_updates} if overlap else {}),
                            **update_policy(
                                policy,
                                reference,
                                episodes,
                                optimiser,
                                config,
                                update=update,
                                **prepared,
                            ),
                        }
                        if slots is not None and slots.busy:
                            next_payloads = slots.join()
                            staged = (horizon_next_seed, next_payloads)
                            store_group(
                                out / f"stale-{update + 1:03d}.pkl", next_payloads
                            )
                        elif next_futures is not None:
                            next_payloads = [item.result() for item in next_futures]
                            staged = (next_seed, next_payloads)
                            store_group(
                                out / f"stale-{update + 1:03d}.pkl", next_payloads
                            )
                        write_checkpoint(out / "last.pt", policy, base, config, metrics)
                        log_metrics(metrics, update)
                        if update % config.eval_every == 0 or update == config.updates:
                            status("validation", update=update)
                            validation = evaluation(
                                out / "last.pt", f"validation-{update:03d}"
                            )
                            metrics["validation"] = validation
                            log_metrics({"validation": validation}, update)
                            if (
                                validation["all_game_over"]
                                and validation["mean_deliveries"] > best
                            ):
                                best = validation["mean_deliveries"]
                                if optimizer_resume:
                                    selection = out / f"selection-{update:03d}.pt"
                                    write_checkpoint(
                                        selection, policy, base, config, metrics
                                    )
                                    pending = out / "best.pending"
                                    pending.write_bytes(selection.read_bytes())
                                    pending.replace(out / "best.pt")
                                else:
                                    write_checkpoint(
                                        out / "best.pt", policy, base, config, metrics
                                    )
                                manifest["best_update"] = update
                            manifest["best_validation_mean"] = best
                        line = json.dumps(metrics, allow_nan=False)
                        if optimizer_resume:
                            write_resume(
                                out / "resume.pt",
                                out / "best.pt",
                                policy,
                                optimiser,
                                config=config,
                                algorithm=algorithm,
                                completed_update=update,
                                best_validation_mean=best,
                                best_update=manifest["best_update"],
                                training_seeds=training_seeds,
                                validation_seeds=validation_seeds,
                                runtime_sha256=manifest["runtime_sha256"],
                                initial_sha256=manifest["initial_sha256"],
                                metrics_line=line,
                            )
                        stream.write(line + "\n")
                        stream.flush()
                        status("update_complete", **metrics)
                        release_trained_group(update)
            finally:
                if slots is not None:
                    slots.close()
            check_source()
            status(
                "complete",
                best_validation_mean=best,
                selected_is_initial=manifest["best_update"] == 0,
            )
            log_summary(
                {
                    "selection": {
                        "best_validation_mean": best,
                        "best_update": manifest["best_update"],
                        "selected_is_initial": manifest["best_update"] == 0,
                    }
                }
            )
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise
    return manifest
