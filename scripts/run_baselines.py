"""Score the untrained references on validation and both proxy splits, and save the numbers to runs/:
the time-in-episode floor (score = frame index) and motion (how far the joints moved over 30 frames).

Neither has parameters, so "train AUC" only shows how the same rule behaves on training episodes;
nothing was fit to them. Each population reports micro AUC and within-episode AUC (failure episodes
only). Run from the repo root: python scripts/run_baselines.py
"""
import json
from datetime import date
from pathlib import Path

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import motion_scores, time_floor_scores
from robovad.proxies import PROXIES
from robovad.report import as_json

BASELINES = {"time_floor": time_floor_scores, "motion_30": motion_scores}


def main() -> None:
    populations = {
        "validation": ev.validation_ranges(),
        "validation, not-dropped check": ev.validation_not_dropped_ranges(),
        "train": ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES),
        **{split.name: split.eval_ranges for split in (make() for make in PROXIES.values())},
    }

    for baseline, score in BASELINES.items():
        print(f"== {baseline}")
        estimates = {}
        for name, ranges in populations.items():
            scores = score(ranges["episode_name"].unique())
            estimates[name] = ev.auc_interval(ranges, scores)
            estimates[f"{name}, failure episodes"] = ev.auc_interval(ev.failure_episode_ranges(ranges), scores)
        for name, estimate in estimates.items():
            print(f"  {name}: {estimate}")

        run_dir = Path("runs") / f"{date.today().isoformat()}_{baseline}"
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics = {"baseline": baseline, "n_resamples": ev.N_RESAMPLES, "seed": ev.SEED, "results": as_json(estimates)}
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"saved {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
