"""Paired comparisons for the normal-only forecaster: against the supervised MLP and the motion baseline,
on the unseen-type proxy and the validation not-dropped check (the two unseen-failure tests).

Each comparison scores both detectors on the same resampled episodes, micro and within failure
episodes. Run from the repo root after the forecaster and MLP runs: python scripts/compare_forecasters.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import evaluate as ev
from robovad.baselines import motion_scores
from robovad.proxies import unseen_type
from robovad.report import as_json

FORECASTERS = ["forecast_state_h10", "forecast_state_action_h10", "forecast_state_h30", "forecast_state_action_h30"]


def load(path: str) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def compare(ranges, scores_a, scores_b) -> dict[str, ev.Estimate]:
    failure_ranges = ev.failure_episode_ranges(ranges)
    return {
        "micro": ev.paired_difference(ranges, scores_a, scores_b),
        "failure episodes": ev.paired_difference(failure_ranges, scores_a, scores_b),
    }


def main() -> None:
    populations = {
        "unseen-type proxy": (unseen_type().eval_ranges, "eval_scores", "_proxy_type",
                              "runs/2026-11-18_mlp_state_proxy_type/eval_scores.npz"),
        "not-dropped check": (ev.validation_not_dropped_ranges(), "val_scores", "",
                              "runs/2026-11-11_mlp_state/val_scores.npz"),
    }
    results = {}
    for population, (ranges, scores_file, suffix, mlp_path) in populations.items():
        mlp = load(mlp_path)
        motion = motion_scores(ranges["episode_name"].unique())
        for forecaster in FORECASTERS:
            scores = load(f"runs/2026-11-18_{forecaster}{suffix}/{scores_file}.npz")
            for reference, reference_scores in {"supervised MLP (state only)": mlp, "motion": motion}.items():
                name = f"{population}: {forecaster} minus {reference}"
                estimates = compare(ranges, scores, reference_scores)
                results[name] = as_json(estimates)
                print(f"{name}: micro {estimates['micro']} | failure episodes {estimates['failure episodes']}")

    run_dir = Path("runs") / f"{date.today().isoformat()}_forecaster_comparisons"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
