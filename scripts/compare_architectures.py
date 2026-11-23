"""Paired comparison: temporal transformer vs window MLP, same inputs, same labels, same loss.

For each population, both models' absolute AUC and the paired differences (transformer minus MLP,
transformer minus the time floor, and for each model state + commands minus state only), pooled and
within failure episodes, on shared resamples.
Caveats: besides the architecture, the transformer differs from the MLP in window (60 vs 30 frames),
dropout (0.1 vs 0.2), parameter count and device (MPS vs CPU); one seed each.

Run from the repo root after the MLP and transformer runs:
    python scripts/compare_architectures.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import evaluate as ev
from robovad.baselines import time_floor_scores
from robovad.proxies import unseen_task, unseen_type, unseen_type_breakdown
from robovad.report import as_json

INPUTS = ("state", "state_action")
RUNS = {  # (model run pattern, scores file) per population source
    "validation": ("runs/{date}_{model}_{inputs}/val_scores.npz", {"mlp": "2026-11-11", "transformer": "2026-11-22"}),
    "type": ("runs/{date}_{model}_{inputs}_proxy_type/eval_scores.npz", {"mlp": "2026-11-18", "transformer": "2026-11-22"}),
    "task": ("runs/{date}_{model}_{inputs}_proxy_task/eval_scores.npz", {"mlp": "2026-11-18", "transformer": "2026-11-22"}),
}


def load(source: str, model: str, inputs: str) -> dict[str, np.ndarray]:
    pattern, dates = RUNS[source]
    return dict(np.load(pattern.format(date=dates[model], model=model, inputs=inputs)))


def both_levels(fn, ranges, *scores) -> dict[str, ev.Estimate]:
    failure_ranges = ev.failure_episode_ranges(ranges)
    return {"micro": fn(ranges, *scores, ev.resample_episodes(ranges)),
            "failure episodes": fn(failure_ranges, *scores, ev.resample_episodes(failure_ranges))}


def main() -> None:
    breakdown = unseen_type_breakdown()
    populations = {
        "validation": ("validation", ev.validation_ranges()),
        "not-dropped check": ("validation", ev.validation_not_dropped_ranges()),
        "task proxy": ("task", unseen_task().eval_ranges),
        "type proxy": ("type", unseen_type().eval_ranges),
        "type proxy, grasp-only": ("type", breakdown["grasp-only"]),
        "type proxy, mixed": ("type", breakdown["mixed"]),
    }
    results = {}

    def record(name: str, estimates: dict[str, ev.Estimate]) -> None:
        results[name] = as_json(estimates)
        print(f"{name}: micro {estimates['micro']} | failure episodes {estimates['failure episodes']}", flush=True)

    for population, (source, ranges) in populations.items():
        floor = time_floor_scores(ranges["episode_name"].unique())
        record(f"{population}: floor", both_levels(ev.auc_interval, ranges, floor))
        for inputs in INPUTS:
            mlp, transformer = load(source, "mlp", inputs), load(source, "transformer", inputs)
            record(f"{population}: mlp {inputs}", both_levels(ev.auc_interval, ranges, mlp))
            record(f"{population}: transformer {inputs}", both_levels(ev.auc_interval, ranges, transformer))
            record(f"{population}: transformer minus mlp, {inputs}",
                   both_levels(ev.paired_difference, ranges, transformer, mlp))
            record(f"{population}: transformer {inputs} minus floor",
                   both_levels(ev.paired_difference, ranges, transformer, floor))
        for model in ("mlp", "transformer"):
            record(f"{population}: {model}, state_action minus state",
                   both_levels(ev.paired_difference, ranges, load(source, model, "state_action"),
                               load(source, model, "state")))

    run_dir = Path("runs") / f"{date.today().isoformat()}_architecture_comparisons"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
