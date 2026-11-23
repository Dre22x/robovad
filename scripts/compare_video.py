"""Paired comparison: linear probes on frozen DINOv2 video features vs the joint-signal MLP.

For each population, each video variant's absolute AUC and the paired differences (video minus the time
floor, video minus the joint MLP with state only and with state + commands, and each motion variant minus
raw), pooled and within failure episodes, on shared resamples.
Caveat: video vs joint compares inputs and model class together (a linear probe at 10 fps vs an MLP on a
30-frame window); a video model matched to the MLP comes with the video transformer.

Run from the repo root after the video probe and MLP runs:
    python scripts/compare_video.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import evaluate as ev
from robovad.baselines import time_floor_scores
from robovad.proxies import unseen_task, unseen_type, unseen_type_breakdown
from robovad.report import as_json

VARIANTS = ("raw", "diff", "raw_diff")
JOINT_INPUTS = ("state", "state_action")
VIDEO_RUN = {"validation": "runs/2026-11-11_video_probe/val_scores_{variant}.npz",
             "task": "runs/2026-11-23_video_probe_proxy_task/eval_scores_{variant}.npz",
             "type": "runs/2026-11-23_video_probe_proxy_type/eval_scores_{variant}.npz"}
MLP_RUN = {"validation": "runs/2026-11-11_mlp_{inputs}/val_scores.npz",
           "task": "runs/2026-11-18_mlp_{inputs}_proxy_task/eval_scores.npz",
           "type": "runs/2026-11-18_mlp_{inputs}_proxy_type/eval_scores.npz"}


def load(path: str) -> dict[str, np.ndarray]:
    return dict(np.load(path))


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
        mlps = {inputs: load(MLP_RUN[source].format(inputs=inputs)) for inputs in JOINT_INPUTS}
        video = {variant: load(VIDEO_RUN[source].format(variant=variant)) for variant in VARIANTS}
        record(f"{population}: floor", both_levels(ev.auc_interval, ranges, floor))
        for inputs, scores in mlps.items():
            record(f"{population}: mlp {inputs}", both_levels(ev.auc_interval, ranges, scores))
        for variant, scores in video.items():
            record(f"{population}: video {variant}", both_levels(ev.auc_interval, ranges, scores))
            record(f"{population}: video {variant} minus floor", both_levels(ev.paired_difference, ranges, scores, floor))
            for inputs in JOINT_INPUTS:
                record(f"{population}: video {variant} minus mlp {inputs}",
                       both_levels(ev.paired_difference, ranges, scores, mlps[inputs]))
        for variant in ("diff", "raw_diff"):
            record(f"{population}: video {variant} minus raw",
                   both_levels(ev.paired_difference, ranges, video[variant], video["raw"]))

    run_dir = Path("runs") / f"{date.today().isoformat()}_video_comparisons"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
