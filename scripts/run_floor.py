"""Score the time-in-episode floor on validation and training, and save the numbers to runs/.

The floor has no parameters, so "train AUC" here only shows how the same rule behaves on the
training episodes; nothing was fit to them. Run from the repo root: python scripts/run_floor.py
"""
import json
from datetime import date
from pathlib import Path

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import time_floor_scores

RUN_DIR = Path("runs") / f"{date.today().isoformat()}_time_floor"


def main() -> None:
    settings = {
        "validation": ev.validation_ranges(),
        "validation, not-dropped check": ev.validation_not_dropped_ranges(),
        "train": ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES),
    }

    results = {}
    for name, ranges in settings.items():
        scores = time_floor_scores(ranges["episode_name"].unique())
        estimate = ev.auc_interval(ranges, scores)
        results[name] = {"auc": estimate.value, "low": estimate.low, "high": estimate.high}
        print(f"{name}: {estimate}")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": "time-in-episode floor (score = frame index t)",
        "n_resamples": ev.N_RESAMPLES,
        "seed": ev.SEED,
        "results": results,
    }
    (RUN_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {RUN_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
