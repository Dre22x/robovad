"""The standard report every model gets, so all rows of the experiment log are comparable."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from robovad import evaluate as ev
from robovad.baselines import time_floor_scores

Scores = dict[str, np.ndarray]


def population_report(name: str, ranges: pd.DataFrame, scores: Scores) -> dict[str, ev.Estimate]:
    """Micro AUC and within-episode AUC (failure episodes only) on one population, each with its
    paired difference against the time floor on the same resamples."""
    floor = time_floor_scores(ranges["episode_name"].unique())
    failure_ranges = ev.failure_episode_ranges(ranges)
    draws, failure_draws = ev.resample_episodes(ranges), ev.resample_episodes(failure_ranges)
    return {
        name: ev.auc_interval(ranges, scores, draws),
        f"{name} minus floor": ev.paired_difference(ranges, scores, floor, draws),
        f"{name}, failure episodes": ev.auc_interval(failure_ranges, scores, failure_draws),
        f"{name}, failure episodes minus floor": ev.paired_difference(failure_ranges, scores, floor, failure_draws),
    }


def validation_report(train_ranges: pd.DataFrame, train_scores: Scores, val_scores: Scores,
                      train_name: str = "train") -> dict:
    """The population report on validation and on the not-dropped check, plus train AUC.

    Prints each line and returns them as {name: {"auc", "low", "high"}} for metrics.json. `train_name`
    labels the train line; a normal-only model should say its train episodes include failures it never
    trained on, so the line is not an in-sample fit.
    """
    estimates = {
        **population_report("validation", ev.validation_ranges(), val_scores),
        **population_report("validation, not-dropped check", ev.validation_not_dropped_ranges(), val_scores),
        train_name: _train_auc(train_ranges, train_scores),
    }
    return _print_and_serialize(estimates)


def proxy_report(name: str, eval_ranges: pd.DataFrame, eval_scores: Scores,
                 train_ranges: pd.DataFrame, train_scores: Scores, train_name: str = "train") -> dict:
    """The population report on a proxy split's evaluation episodes, plus train AUC (see validation_report)."""
    estimates = {
        **population_report(name, eval_ranges, eval_scores),
        train_name: _train_auc(train_ranges, train_scores),
    }
    return _print_and_serialize(estimates)


def _train_auc(train_ranges: pd.DataFrame, train_scores: Scores) -> ev.Estimate:
    """Train AUC, for spotting under- or overfitting; 200 resamples, since it never drives a decision
    and the training set is large."""
    return ev.auc_interval(train_ranges, train_scores, ev.resample_episodes(train_ranges, n_resamples=200))


def _print_and_serialize(estimates: dict[str, ev.Estimate]) -> dict:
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
