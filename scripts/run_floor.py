"""Score the time-in-episode floor on validation and both proxy splits, and save the numbers to runs/.

The floor has no parameters, so "train AUC" here only shows how the same rule behaves on training
episodes; nothing was fit to them. Each population reports micro AUC and within-episode AUC (failure
episodes only). Run from the repo root: python scripts/run_floor.py
"""
import json
from datetime import date
from pathlib import Path

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import time_floor_scores
from robovad.proxies import PROXIES
from robovad.report import as_json

RUN_DIR = Path("runs") / f"{date.today().isoformat()}_time_floor"


def main() -> None:
    populations = {
        "validation": ev.validation_ranges(),
        "validation, not-dropped check": ev.validation_not_dropped_ranges(),
        "train": ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES),
        **{split.name: split.eval_ranges for split in (make() for make in PROXIES.values())},
    }

    estimates = {}
    for name, ranges in populations.items():
        scores = time_floor_scores(ranges["episode_name"].unique())
        estimates[name] = ev.auc_interval(ranges, scores)
        failure_ranges = ev.failure_episode_ranges(ranges)
        estimates[f"{name}, failure episodes"] = ev.auc_interval(failure_ranges, scores)
    for name, estimate in estimates.items():
        print(f"{name}: {estimate}")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": "time-in-episode floor (score = frame index t)",
        "n_resamples": ev.N_RESAMPLES,
        "seed": ev.SEED,
        "results": as_json(estimates),
    }
    (RUN_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {RUN_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
