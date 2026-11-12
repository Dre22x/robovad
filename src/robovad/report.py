"""The standard validation report every model gets, so all rows of the experiment log are comparable."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from robovad import evaluate as ev
from robovad.baselines import time_floor_scores

Scores = dict[str, np.ndarray]


def validation_report(train_ranges: pd.DataFrame, train_scores: Scores, val_scores: Scores) -> dict:
    """Validation AUC, the paired difference against the floor, the not-dropped check, and train AUC.

    Prints each line and returns them as {name: {"auc", "low", "high"}} for metrics.json.
    """
    val_ranges = ev.validation_ranges()
    draws = ev.resample_episodes(val_ranges)
    floor = time_floor_scores(val_ranges["episode_name"].unique())
    estimates = {
        "validation": ev.auc_interval(val_ranges, val_scores, draws),
        "validation minus floor": ev.paired_difference(val_ranges, val_scores, floor, draws),
        "validation, not-dropped check": ev.auc_interval(ev.validation_not_dropped_ranges(), val_scores),
        "train": ev.auc_interval(train_ranges, train_scores),
    }
    for name, estimate in estimates.items():
        print(f"  {name}: {estimate}")
    return as_json(estimates)


def as_json(estimates: dict[str, ev.Estimate]) -> dict:
    return {name: {"auc": e.value, "low": e.low, "high": e.high} for name, e in estimates.items()}


def save_run(run_dir: Path, **files) -> None:
    """Write each keyword as run_dir/<name>.npz if its name contains "scores" (per-episode score arrays),
    otherwise as run_dir/<name>.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if "scores" in name:
            np.savez_compressed(run_dir / f"{name}.npz", **content)
        else:
            (run_dir / f"{name}.json").write_text(json.dumps(content, indent=2))
    print(f"saved {run_dir}")
