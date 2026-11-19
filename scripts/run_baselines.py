"""Score the untrained references on validation and both proxy splits, and save the numbers to runs/:
the time-in-episode floor (score = frame index), motion (how far the joints moved over 30 frames,
unscaled), and zero-change at 10 and 30 frames (the forecaster's score with a "no change" prediction,
scaled per joint on the population's training normal episodes; the forecaster's matched reference).

Neither has parameters, so "train AUC" only shows how the same rule behaves on training episodes;
nothing was fit to them. Each population reports micro AUC and within-episode AUC (failure episodes
only). Run from the repo root: python scripts/run_baselines.py
"""
import json
from datetime import date
from pathlib import Path

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import motion_scores, time_floor_scores, zero_change_scores
from robovad.proxies import PROXIES
from robovad.report import as_json

# Each baseline maps (episodes, training normal episodes) to scores; only zero-change uses the normals.
BASELINES = {
    "time_floor": lambda episodes, normals: time_floor_scores(episodes),
    "motion_30": lambda episodes, normals: motion_scores(episodes),
    "zero_change_10": lambda episodes, normals: zero_change_scores(episodes, normals, horizon=10),
    "zero_change_30": lambda episodes, normals: zero_change_scores(episodes, normals, horizon=30),
}


def main() -> None:
    train = ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES)
    train_normals = ev.normal_episodes(train)
    splits = [make() for make in PROXIES.values()]
    populations = {  # name: (ranges, the training normal episodes that set the zero-change scale)
        "validation": (ev.validation_ranges(), train_normals),
        "validation, not-dropped check": (ev.validation_not_dropped_ranges(), train_normals),
        "train": (train, train_normals),
        **{split.name: (split.eval_ranges, ev.normal_episodes(split.train_ranges)) for split in splits},
    }

    for baseline, score in BASELINES.items():
        print(f"== {baseline}")
        estimates = {}
        for name, (ranges, normals) in populations.items():
            scores = score(ranges["episode_name"].unique(), normals)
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
