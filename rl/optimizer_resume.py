"""Completed-update optimizer resume for structured PPO and GRPO.

`resume.pt` is written only after an update's minibatches, validation, and
selection have finished. It stores the policy weights, optimizer moments, the CPU
generator state that orders the next update's minibatches, and which checkpoint
was selected. A new run stores Muon and AdamW moments. An older file stores
AdamW moments and resumes as AdamW. `best.pt` and `last.pt` stay weights-only.
A run that dies during an update continues from the previous completed update.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import torch

FORMAT = "ppo-optimizer-resume-v1"

_REQUIRED = (
    "format",
    "algorithm",
    "completed_update",
    "next_update",
    "best_validation_mean",
    "best_update",
    "best_sha256",
    "training_seeds",
    "validation_seeds",
    "config",
    "runtime_sha256",
    "initial_sha256",
    "metrics_line",
    "state_dict",
    "optimizer",
    "torch_rng_state",
)


def write_resume(
    path,
    best,
    policy,
    optimizer,
    *,
    config,
    algorithm,
    completed_update,
    best_validation_mean,
    best_update,
    training_seeds,
    validation_seeds,
    runtime_sha256,
    initial_sha256,
    metrics_line,
):
    if not best.is_file():
        raise ValueError(
            f"{best} is missing, so resume cannot record which checkpoint was selected"
        )
    recorded = json.loads(metrics_line)
    if recorded.get("update") != completed_update:
        raise ValueError(
            f"metrics for update {recorded.get('update')!r} cannot be saved as completed update {completed_update}"
        )
    payload = {
        "format": FORMAT,
        "algorithm": algorithm,
        "completed_update": completed_update,
        "next_update": completed_update + 1,
        "best_validation_mean": best_validation_mean,
        "best_update": best_update,
        "best_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
        "training_seeds": list(training_seeds),
        "validation_seeds": list(validation_seeds),
        "config": asdict(config),
        "runtime_sha256": runtime_sha256,
        "initial_sha256": initial_sha256,
        "metrics_line": metrics_line,
        "state_dict": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state().clone(),
    }
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def record_resume_continuation(path, config, runtime_sha256):
    """Store a resumed validation interval and source digest before the next update."""

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["config"] = asdict(config)
    payload["runtime_sha256"] = runtime_sha256
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def align_metrics_log(path, completed_update, metrics_line):
    """Append the saved update line when a crash landed between resume.pt and the log."""

    if not path.is_file():
        raise ValueError(
            f"{path} is missing, so resume cannot append training metrics. Start a fresh run."
        )
    text = path.read_text()
    if text and not text.endswith("\n"):
        raise ValueError(
            f"{path} ends with a partial line. The last update was not fully recorded; do not hand-edit it. Start a fresh run."
        )
    lines = [line for line in text.splitlines() if line]
    if not lines:
        if completed_update != 1:
            raise ValueError(
                f"{path} is empty but resume.pt completed update {completed_update}. The log and optimizer snapshot disagree; start a fresh run."
            )
        path.write_text(metrics_line + "\n")
        return
    try:
        last_update = json.loads(lines[-1]).get("update")
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path} last line is not JSON ({error}). Start a fresh run."
        ) from error
    if last_update == completed_update:
        return
    if last_update == completed_update - 1:
        with path.open("a") as stream:
            stream.write(metrics_line + "\n")
        return
    raise ValueError(
        f"{path} ends at update {last_update} but resume.pt completed update {completed_update}. The log and optimizer snapshot disagree; start a fresh run."
    )


def load_resume(
    path,
    *,
    out,
    config,
    algorithm,
    training_seeds,
    validation_seeds,
    runtime_sha256,
    accept_source_change=False,
):
    if not path.is_file():
        raise ValueError(
            f"{out} has no {path.name}. This run saved no completed update. "
            "best.pt and last.pt store weights only; loading either as a new run starts a new Adam. "
            "Finish an update, or start a fresh run in a new folder."
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(
            f"{path} could not be read as a PPO resume checkpoint ({error}). Leave the file in place and start a fresh run."
        ) from error
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        found = (
            payload.get("format")
            if isinstance(payload, dict)
            else type(payload).__name__
        )
        raise ValueError(
            f"{path} format is {found!r}, expected {FORMAT!r}. It is not an optimizer resume file."
        )
    missing = [key for key in _REQUIRED if key not in payload]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}. It is not a complete PPO resume file; start a fresh run."
        )
    if payload["algorithm"] != algorithm:
        raise ValueError(
            f"{path} algorithm is {payload['algorithm']!r}, expected {algorithm!r}. Resume stays inside the run that wrote the file."
        )
    if payload["next_update"] != payload["completed_update"] + 1:
        raise ValueError(
            f"{path} next_update is {payload['next_update']} after completed update {payload['completed_update']}. A resume file continues at the following update; start a fresh run."
        )
    try:
        recorded = json.loads(payload["metrics_line"])
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path} metrics line is not JSON ({error}). Start a fresh run."
        ) from error
    if recorded.get("update") != payload["completed_update"]:
        raise ValueError(
            f"{path} metrics are for update {recorded.get('update')!r} but the file says update {payload['completed_update']} completed. Start a fresh run."
        )
    _same_sequence(
        "training seeds",
        payload["training_seeds"],
        training_seeds,
        "--seeds",
    )
    _same_sequence(
        "validation seeds",
        payload["validation_seeds"],
        validation_seeds,
        "--validation-seeds",
    )
    saved = payload["config"]
    current = asdict(config)
    # Optional execution controls did not exist in older snapshots. Keep the
    # raw saved config intact for the independent manifest consistency check.
    execution_keys = {"device", "whole_group_batch", "stale_overlap"} & set(current)
    # decisions_per_game was added after the whole-game runs. An old resume file
    # omits it and means 0. A file that records it must keep that count.
    optional_absent = {"decisions_per_game"}
    if (
        set(saved) - execution_keys - optional_absent
        != set(current) - execution_keys - optional_absent
    ):
        raise ValueError(
            f"resume.pt config fields do not match this trainer (saved {sorted(saved)}, current {sorted(current)}). Start a fresh run with the current trainer."
        )
    for key, saved_value in saved.items():
        if key in ("updates", "eval_every") or key in execution_keys:
            continue
        if current[key] != saved_value:
            raise ValueError(
                f"resume config {key} is {saved_value!r} but this command set {current[key]!r}. Repeat the original settings and change only --updates or --eval-every."
            )
    if saved.get("decisions_per_game", 0) != current.get("decisions_per_game", 0):
        raise ValueError(
            f"resume config decisions_per_game is {saved.get('decisions_per_game', 0)!r} "
            f"but this command set {current.get('decisions_per_game', 0)!r}. "
            "A whole-game run stays at 0. A fixed-horizon run repeats its --decisions-per-game."
        )
    if config.updates <= payload["completed_update"]:
        raise ValueError(
            f"{path.name} completed update {payload['completed_update']}; --updates {config.updates} would not continue. Pass --updates greater than {payload['completed_update']}."
        )
    if payload["runtime_sha256"] != runtime_sha256 and not accept_source_change:
        raise ValueError(
            f"source digest {runtime_sha256} does not match resume.pt {payload['runtime_sha256']}. Optimizer resume requires the same game and policy source; pass --accept-source-change after a reviewed edit, or start a fresh run."
        )
    manifest_path = out / "run.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"{out} has resume.pt but no run.json, so provenance cannot be checked. Keep the original run folder or start a fresh run."
        )
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{manifest_path} is not JSON ({error}). Keep the original run folder or start a fresh run."
        ) from error
    if manifest.get("algorithm") != algorithm:
        raise ValueError(
            f"{manifest_path} algorithm is {manifest.get('algorithm')!r}, expected {algorithm!r}. Resume stays inside the run that wrote the file."
        )
    if (
        manifest.get("runtime_sha256") != payload["runtime_sha256"]
        and not accept_source_change
    ):
        raise ValueError(
            f"{manifest_path} source digest {manifest.get('runtime_sha256')} does not match resume.pt {payload['runtime_sha256']}. Start a fresh run after review."
        )
    if manifest.get("initial_sha256") != payload["initial_sha256"]:
        raise ValueError(
            f"{manifest_path} initial_sha256 {manifest.get('initial_sha256')} does not match resume.pt {payload['initial_sha256']}. Start a fresh run."
        )
    _manifest_agrees(manifest_path, manifest, payload)
    source = out / "source.pt"
    if not source.is_file():
        raise ValueError(
            f"{source} is missing, so the resumed policy architecture is unknown. Start a fresh run."
        )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != payload["initial_sha256"]:
        raise ValueError(
            f"{source} hash {source_hash} does not match resume.pt initial_sha256 {payload['initial_sha256']}. The initialization snapshot changed; start a fresh run."
        )
    ensure_selected_checkpoint(out, payload["best_update"], payload["best_sha256"])
    return payload


def ensure_selected_checkpoint(out, best_update, expected_hash):
    """Put the selected bytes back into best.pt from selection-NNN.pt when they differ."""

    best = out / "best.pt"
    if _sha256(best) == expected_hash:
        return
    selection = out / f"selection-{best_update:03d}.pt"
    if _sha256(selection) != expected_hash:
        raise ValueError(
            f"{best} no longer matches the checkpoint selected at update {best_update}, and {selection} does not contain that checkpoint either. Restore selection-{best_update:03d}.pt or start a fresh run; resume will not replace the selection history."
        )
    pending = out / "best.pending"
    pending.write_bytes(selection.read_bytes())
    pending.replace(best)


def _sha256(path):
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_agrees(manifest_path, manifest, payload):
    for label, key in (
        ("training seeds", "training_seeds"),
        ("validation seeds", "validation_seeds"),
    ):
        if list(manifest.get(key, [])) != list(payload[key]):
            raise ValueError(
                f"{manifest_path} {label} {manifest.get(key)!r} do not match resume.pt {list(payload[key])!r}. The run manifest and optimizer snapshot disagree; start a fresh run."
            )
    recorded = manifest.get("config")
    if not isinstance(recorded, dict):
        raise ValueError(
            f"{manifest_path} has no config object. The run manifest and optimizer snapshot disagree; start a fresh run."
        )
    for key, value in payload["config"].items():
        if key in ("updates", "eval_every"):
            continue
        if recorded.get(key) != value:
            raise ValueError(
                f"{manifest_path} config {key} is {recorded.get(key)!r} but resume.pt has {value!r}. The run manifest and optimizer snapshot disagree; start a fresh run."
            )


def _same_sequence(label, saved, current, flag):
    if list(saved) != list(current):
        raise ValueError(
            f"{label} {list(current)!r} do not match resume.pt {list(saved)!r}. Pass the same {flag}; resume keeps the original map order."
        )
