"""Paired comparisons for the normal-only forecaster (revised after the Nov 18 independent review).

For each population, every forecaster gets its absolute AUC and, where they apply, paired differences
against matched references, micro and within failure episodes:
    supervised:   the MLP with the same inputs (state only vs state only; state + commands vs the same)
    floor:        the time-in-episode floor
    zero-change:  the untrained "no change" prediction at the same horizon and per-joint scaling
plus the paired input comparison (state + commands minus state only) at each horizon, for the
forecasters and for the supervised MLPs.

Populations: the unseen-type proxy and its grasp-only, mixed and drop-only parts; the validation
not-dropped check; the unseen-task proxy (input comparisons only).

Run from the repo root after the forecaster and MLP runs:
    python scripts/compare_forecasters.py
    python scripts/compare_forecasters.py --populations "type proxy, grasp-only"   # adds to saved results
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import time_floor_scores, zero_change_scores
from robovad.proxies import unseen_task, unseen_type, unseen_type_breakdown
from robovad.report import as_json

INPUTS = ("state", "state_action")
HORIZONS = (10, 30)
FORECAST_RUN = "runs/2026-11-18_forecast_{inputs}_h{horizon}{suffix}/{scores}.npz"
MLP_RUN = {"type": "runs/2026-11-18_mlp_{inputs}_proxy_type/eval_scores.npz",
           "task": "runs/2026-11-18_mlp_{inputs}_proxy_task/eval_scores.npz",
           "validation": "runs/2026-11-11_mlp_{inputs}/val_scores.npz"}


def load(path: str) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def population_specs() -> dict[str, dict]:
    """Each population's ranges, where its scores live, the normal episodes that set the zero-change
    scale, and which analyses apply."""
    full_train = ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES)
    type_split, task_split = unseen_type(), unseen_task()
    breakdown = unseen_type_breakdown()
    type_scores = {"suffix": "_proxy_type", "scores": "eval_scores", "mlp": "type",
                   "normals": ev.normal_episodes(type_split.train_ranges)}
    return {
        "type proxy": {"ranges": type_split.eval_ranges, **type_scores, "references": True},
        # All three references (working rule 1); floor and supervised were missing before Nov 23.
        "type proxy, grasp-only": {"ranges": breakdown["grasp-only"], **type_scores, "references": True},
        "type proxy, mixed": {"ranges": breakdown["mixed"], **type_scores, "references": False},
        # Drop-only episodes are training episodes, but the normal-only forecaster never trained on them;
        # the supervised MLP did, so it gets no comparison here.
        "type proxy, drop-only": {"ranges": breakdown["drop-only"], **type_scores, "scores": "train_scores",
                                  "eval_scores_for_normals": "eval_scores", "mlp": None, "references": ["zero-change"]},
        "not-dropped check": {"ranges": ev.validation_not_dropped_ranges(), "suffix": "", "scores": "val_scores",
                              "mlp": "validation", "normals": ev.normal_episodes(full_train), "references": True},
        "task proxy": {"ranges": task_split.eval_ranges, "suffix": "_proxy_task", "scores": "eval_scores",
                       "mlp": "task", "normals": ev.normal_episodes(task_split.train_ranges),
                       "references": False, "absolute": False},
    }


def forecaster_scores(spec: dict, inputs: str, horizon: int) -> dict[str, np.ndarray]:
    scores = load(FORECAST_RUN.format(inputs=inputs, horizon=horizon, suffix=spec["suffix"], scores=spec["scores"]))
    if "eval_scores_for_normals" in spec:  # drop-only: failure episodes from train scores, normals from eval scores
        scores |= load(FORECAST_RUN.format(inputs=inputs, horizon=horizon, suffix=spec["suffix"],
                                           scores=spec["eval_scores_for_normals"]))
    return scores


def both_levels(fn, ranges, *scores) -> dict[str, ev.Estimate]:
    """Run an interval or paired comparison pooled and within failure episodes, on shared resamples."""
    failure_ranges = ev.failure_episode_ranges(ranges)
    return {"micro": fn(ranges, *scores, ev.resample_episodes(ranges)),
            "failure episodes": fn(failure_ranges, *scores, ev.resample_episodes(failure_ranges))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--populations", nargs="+", help="only these populations (default: all)")
    args = parser.parse_args()
    results = {}

    def record(name: str, estimates: dict[str, ev.Estimate]) -> None:
        results[name] = as_json(estimates)
        print(f"{name}: micro {estimates['micro']} | failure episodes {estimates['failure episodes']}", flush=True)

    specs = population_specs()
    for population, spec in specs.items():
        if args.populations and population not in args.populations:
            continue
        ranges = spec["ranges"]
        episodes = ranges["episode_name"].unique()
        floor = time_floor_scores(episodes)
        forecasters = {(i, h): forecaster_scores(spec, i, h) for i in INPUTS for h in HORIZONS}
        mlps = {i: load(MLP_RUN[spec["mlp"]].format(inputs=i)) for i in INPUTS} if spec["mlp"] else {}

        for (inputs, horizon), scores in forecasters.items():
            tag = f"{population}: forecast {inputs} h{horizon}"
            if spec.get("absolute", True):
                record(tag, both_levels(ev.auc_interval, ranges, scores))
            references = ["supervised", "floor", "zero-change"] if spec["references"] is True else spec["references"] or []
            if "supervised" in references:
                record(f"{tag} minus supervised {inputs}", both_levels(ev.paired_difference, ranges, scores, mlps[inputs]))
            if "floor" in references:
                record(f"{tag} minus floor", both_levels(ev.paired_difference, ranges, scores, floor))
            if "zero-change" in references:
                zero = zero_change_scores(episodes, spec["normals"], horizon)
                record(f"{tag} minus zero-change h{horizon}", both_levels(ev.paired_difference, ranges, scores, zero))
        for horizon in HORIZONS:
            record(f"{population}: forecast h{horizon}, state_action minus state",
                   both_levels(ev.paired_difference, ranges, forecasters[("state_action", horizon)], forecasters[("state", horizon)]))
        if spec.get("absolute", True):
            for horizon in HORIZONS:
                record(f"{population}: zero-change h{horizon}",
                       both_levels(ev.auc_interval, ranges, zero_change_scores(episodes, spec["normals"], horizon)))
        for inputs, scores in mlps.items():
            if spec.get("absolute", True):
                record(f"{population}: supervised {inputs}", both_levels(ev.auc_interval, ranges, scores))
        if mlps:
            record(f"{population}: supervised, state_action minus state",
                   both_levels(ev.paired_difference, ranges, mlps["state_action"], mlps["state"]))

    run_dir = Path("runs") / f"{date.today().isoformat()}_forecaster_comparisons"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    previous = json.loads(metrics_path.read_text()) if args.populations and metrics_path.exists() else {}
    metrics_path.write_text(json.dumps(previous | results, indent=2))  # a partial run adds to the full one
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
