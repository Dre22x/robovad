"""Every number in the milestone's results table, recomputed from the saved validation scores.

Adds single-cube columns: all 7 validation episodes with seen failures are single-cube pick-and-place,
so pooled validation partly rewards recognizing the task, and pooling episodes of different lengths
hides how much timing alone explains (the floor rises from 54 pooled to 71 within single-cube).
Scoring only single-cube episodes removes both effects. Train AUC is read from each run's
metrics.json (probe train scores are not saved).

Run from the repo root: python scripts/milestone_table.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import time_floor_scores
from robovad.report import as_json

# row label: (saved validation scores, metrics.json, key of the train result in that file)
ROWS = {
    "Time-in-episode floor": (None, "runs/2026-11-11_time_floor/metrics.json", ("results", "train")),
    "MLP, state + commands": ("runs/2026-11-11_mlp_state_action/val_scores.npz",
                              "runs/2026-11-11_mlp_state_action/metrics.json", ("results", "train")),
    "MLP, state only": ("runs/2026-11-11_mlp_state/val_scores.npz",
                        "runs/2026-11-11_mlp_state/metrics.json", ("results", "train")),
    "Video probe, raw": ("runs/2026-11-11_video_probe/val_scores_raw.npz",
                         "runs/2026-11-11_video_probe/metrics.json", ("results", "raw", "train")),
    "Video probe, differences": ("runs/2026-11-11_video_probe/val_scores_diff.npz",
                                 "runs/2026-11-11_video_probe/metrics.json", ("results", "diff", "train")),
    "Video probe, raw + differences": ("runs/2026-11-11_video_probe/val_scores_raw_diff.npz",
                                       "runs/2026-11-11_video_probe/metrics.json", ("results", "raw+diff", "train")),
    "Control: MLP, state + commands": ("runs/2026-11-13_mlp_state_action_control_shifted/val_scores.npz",
                                       "runs/2026-11-13_mlp_state_action_control_shifted/metrics.json",
                                       ("results", "train")),
    "Control: MLP, state only": ("runs/2026-11-13_mlp_state_control_shifted/val_scores.npz",
                                 "runs/2026-11-13_mlp_state_control_shifted/metrics.json", ("results", "train")),
    "Control: video probe, raw": ("runs/2026-11-13_video_probe_control_shifted/val_scores_raw.npz",
                                  "runs/2026-11-13_video_probe_control_shifted/metrics.json",
                                  ("results", "raw", "train")),
}


def main() -> None:
    val = ev.validation_ranges()
    single_cube = val[val["episode_name"].map(rd.task_of) == "h_pickandplace"]
    not_dropped = ev.validation_not_dropped_ranges()
    draws = ev.resample_episodes(val)
    single_cube_draws = ev.resample_episodes(single_cube)
    # Failure episodes only: within single-cube, failure episodes are longer than normal ones, so the
    # floor there partly detects long episodes. Scoring only episodes that contain failures asks
    # whether a model finds *when* the failure happens.
    has_failure = single_cube.groupby("episode_name")["label"].transform("max") == 1
    failure_episodes = single_cube[has_failure]
    failure_draws = ev.resample_episodes(failure_episodes)
    floor = time_floor_scores(rd.load_split("validation"))

    table = {}
    for row, (scores_path, metrics_path, train_key) in ROWS.items():
        scores = floor if scores_path is None else dict(np.load(scores_path))
        train = json.loads(Path(metrics_path).read_text())
        for key in train_key:
            train = train[key]
        estimates = {
            "validation": ev.auc_interval(val, scores, draws),
            "single-cube validation": ev.auc_interval(single_cube, scores),
            "failure episodes only": ev.auc_interval(failure_episodes, scores, failure_draws),
            "not-dropped check": ev.auc_interval(not_dropped, scores),
        }
        if scores_path is not None:
            estimates["minus floor (paired)"] = ev.paired_difference(val, scores, floor, draws)
            estimates["single-cube minus floor (paired)"] = ev.paired_difference(
                single_cube, scores, floor, single_cube_draws)
            estimates["failure episodes minus floor (paired)"] = ev.paired_difference(
                failure_episodes, scores, floor, failure_draws)
        table[row] = {**as_json(estimates), "train": train}
        print(f"{row:32s} " + " | ".join(f"{name} {e}" for name, e in estimates.items())
              + f" | train {100 * train['auc']:.1f}")

    run_dir = Path("runs") / f"{date.today().isoformat()}_milestone_table"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(table, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
