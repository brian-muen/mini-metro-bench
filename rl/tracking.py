"""Scoped W&B metrics for CLI training; library calls remain local by default."""

from __future__ import annotations

import importlib
import json
import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real
from pathlib import Path

_ACTIVE = ContextVar("training_tracker", default=None)


def add_tracking_args(parser):
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        # Off unless asked for: set WANDB_MODE=online (and WANDB_ENTITY) to log runs.
        default=os.environ.get("WANDB_MODE", "disabled"),
    )
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument(
        "--wandb-project", default=os.environ.get("WANDB_PROJECT", "rl-mini-metro")
    )
    parser.add_argument("--wandb-name")


def numeric_metrics(values, prefix=""):
    result = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            result.update(numeric_metrics(value, name))
        elif isinstance(value, Real) and math.isfinite(value):
            result[name] = value if isinstance(value, (int, float)) else float(value)
    return result


@contextmanager
def tracking(args, out, algorithm, config):
    """Log scalars/config only: no files, code, console or system telemetry."""
    if args.wandb_mode == "disabled":
        yield None
        return
    try:
        sdk = importlib.import_module("wandb")
    except ModuleNotFoundError as error:
        raise ValueError(
            "W&B tracking requires wandb; run inside the Pixi dev environment "
            "(pixi run -e dev ...) or pass --wandb-mode disabled"
        ) from error
    directory = Path(out).parent / (Path(out).name + "-tracking")
    directory.mkdir(parents=True, exist_ok=True)
    run = sdk.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=args.wandb_name or Path(out).name,
        mode=args.wandb_mode,
        dir=str(directory),
        job_type=algorithm,
        config={"algorithm": algorithm, **config},
        settings=sdk.Settings(
            disable_git=True,
            save_code=False,
            console="off",
            x_disable_meta=True,
            x_disable_stats=True,
            x_disable_machine_info=True,
            x_save_requirements=False,
            x_disable_viewer=True,
        ),
    )
    token = _ACTIVE.set(run)
    failed = True
    try:
        run.define_metric("progress")
        run.define_metric("*", step_metric="progress")
        (directory / "run.json").write_text(
            json.dumps(
                {
                    "id": run.id,
                    "url": run.url,
                    "entity": args.wandb_entity,
                    "project": args.wandb_project,
                    "mode": args.wandb_mode,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"W&B tracking: {run.url or args.wandb_mode}", flush=True)
        yield run
        failed = False
    finally:
        _ACTIVE.reset(token)
        run.finish(exit_code=int(failed))


def log_metrics(metrics, step):
    run = _ACTIVE.get()
    if run is not None:
        run.log({"progress": step, **numeric_metrics(metrics)})


def log_summary(metrics):
    run = _ACTIVE.get()
    if run is not None:
        run.summary.update(numeric_metrics(metrics))
