"""Paired comparison: the transformer on frozen DINOv2 video features vs the same transformer on joint signals.

Same architecture, settings, window span (2 s), labels and loss; only the inputs differ. For each
population, each video transformer's absolute AUC and the paired differences (video transformer minus the
floor, minus the joint transformer with state only and with state + commands, minus the linear probe on the
same features, and raw+diff minus raw), pooled and within failure episodes, on shared resamples.
Score-rate check: the joint transformers' scores held every third frame, exactly as video scores are, and
the held minus original difference; this measures how much of a gap the 10 fps score rate alone can explain.
Caveats: one seed each; fixed epochs give video a third of the gradient steps (10 fps samples); most of the
video model's parameters sit in its unregularized input layer; "video" here means frozen global DINOv2
summaries ([CLS] + mean patch token).

Run from the repo root after the transformer and video probe runs:
    python scripts/compare_video_transformer.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import evaluate as ev
from robovad import video as rv
from robovad.baselines import time_floor_scores
from robovad.proxies import unseen_task, unseen_type, unseen_type_breakdown
from robovad.report import as_json

VIDEO_INPUTS = ("raw", "raw_diff")
JOINT_INPUTS = ("state", "state_action")
SCORES = {"validation": "val_scores", "task": "eval_scores", "type": "eval_scores"}
SUFFIX = {"validation": "", "task": "_proxy_task", "type": "_proxy_type"}
PROBE_RUN = {"validation": "runs/2026-11-11_video_probe/val_scores_{inputs}.npz",
             "task": "runs/2026-11-23_video_probe_proxy_task/eval_scores_{inputs}.npz",
             "type": "runs/2026-11-23_video_probe_proxy_type/eval_scores_{inputs}.npz"}


def load(path: str) -> dict[str, np.ndarray]:
    return dict(np.load(path))


def transformer(source: str, inputs: str, run_date: str) -> dict[str, np.ndarray]:
    return load(f"runs/{run_date}_transformer_{inputs}{SUFFIX[source]}/{SCORES[source]}.npz")


def hold_every_third_frame(scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each frame takes the score of the latest frame t with t % 3 == 0, the video features' sampling."""
    return {e: rv.to_frames(s[::3], np.arange(0, len(s), 3), e) for e, s in scores.items()}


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
        joint = {inputs: transformer(source, inputs, "2026-11-22") for inputs in JOINT_INPUTS}
        video = {inputs: transformer(source, f"video_{inputs}", "2026-11-23") for inputs in VIDEO_INPUTS}
        record(f"{population}: floor", both_levels(ev.auc_interval, ranges, floor))
        for inputs, scores in joint.items():
            record(f"{population}: joint transformer {inputs}", both_levels(ev.auc_interval, ranges, scores))
            held = hold_every_third_frame(scores)
            record(f"{population}: joint transformer {inputs}, held every third frame",
                   both_levels(ev.auc_interval, ranges, held))
            record(f"{population}: joint transformer {inputs}, held minus original",
                   both_levels(ev.paired_difference, ranges, held, scores))
        for inputs, scores in video.items():
            tag = f"{population}: video transformer {inputs}"
            record(tag, both_levels(ev.auc_interval, ranges, scores))
            record(f"{tag} minus floor", both_levels(ev.paired_difference, ranges, scores, floor))
            for joint_inputs in JOINT_INPUTS:
                record(f"{tag} minus joint transformer {joint_inputs}",
                       both_levels(ev.paired_difference, ranges, scores, joint[joint_inputs]))
            probe = load(PROBE_RUN[source].format(inputs=inputs))
            record(f"{tag} minus video probe {inputs}", both_levels(ev.paired_difference, ranges, scores, probe))
        record(f"{population}: video transformer, raw_diff minus raw",
               both_levels(ev.paired_difference, ranges, video["raw_diff"], video["raw"]))

    run_dir = Path("runs") / f"{date.today().isoformat()}_video_transformer_comparisons"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
