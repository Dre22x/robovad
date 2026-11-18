"""Linear probes on frozen DINOv2 features: does the video carry a failure signal a linear model can read?

Each sampled frame (10 fps) is described by both cameras' features concatenated (2 x 768). Three variants:
    raw         the features of the frame itself (appearance)
    diff        the change since the previous sampled frame, 0.1 s earlier (a crude stand-in for motion)
    raw+diff    both side by side
A class-balanced logistic regression is fit on training frames and scores every validation frame.
Frames between samples take the score of the latest sampled frame at or before them, so a score
uses only the past, like the joint-signal models.

Run from the repo root, after scripts/extract_dinov2.py:
    python scripts/probe_video.py
    python scripts/probe_video.py --shift-labels --variants raw   # leak control
"""
import argparse
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from robovad import data as rd
from robovad import evaluate as ev
from robovad.report import as_json, save_run, validation_report
from robovad.training import shift_labels

FEATURES = Path("features/dinov2_vits14")
VARIANTS = ("raw", "diff", "raw+diff")
C = 1.0  # fixed regularization; not tuned, because tuning on 7 positive validation episodes picks noise


def load_episode(episode: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sampled frame numbers and each variant's features for one episode."""
    stored = np.load(FEATURES / f"{episode}.npz")
    raw = np.concatenate([stored["left"], stored["right"]], axis=1).astype(np.float32)
    diff = np.diff(raw, axis=0, prepend=raw[:1])  # first sample: no earlier frame, so no change
    return stored["frame_index"], {"raw": raw, "diff": diff, "raw+diff": np.concatenate([raw, diff], axis=1)}


def load_split(episodes: list[str]) -> dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]:
    return {episode: load_episode(episode) for episode in episodes}


def fit(variant: str, train: dict, labels: dict[str, np.ndarray]):
    """Fit on every sampled training frame that the scoring rule scores (label 0 or 1)."""
    x, y = [], []
    for episode, (frame_index, features) in train.items():
        frame_labels = labels[episode][frame_index]
        scored = frame_labels >= 0
        x.append(features[variant][scored])
        y.append(frame_labels[scored])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
    return model.fit(np.concatenate(x), np.concatenate(y))


def frame_scores(model, variant: str, split: dict) -> dict[str, np.ndarray]:
    """One score per frame: each frame takes the score of the latest sampled frame at or before it."""
    scores = {}
    for episode, (frame_index, features) in split.items():
        sampled = model.decision_function(features[variant])
        latest_sample = np.searchsorted(frame_index, np.arange(rd.episode_length(episode)), side="right") - 1
        scores[episode] = sampled[latest_sample]
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--shift-labels", action="store_true", help="leak control: train on misaligned labels")
    args = parser.parse_args()

    train_episodes, val_episodes = rd.load_split("train"), rd.load_split("validation")
    missing = [e for e in train_episodes + val_episodes if not (FEATURES / f"{e}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} episodes have no features yet, e.g. {missing[0]}; run extract_dinov2.py")

    train_ranges = ev.scoring_ranges(train_episodes, ev.SEEN_TYPES, ev.UNSEEN_TYPES)
    train_labels = ev.frame_labels(train_ranges)
    if args.shift_labels:
        train_labels = shift_labels(train_labels)
    train, val = load_split(train_episodes), load_split(val_episodes)

    results, val_scores = {}, {}
    for variant in args.variants:
        print(f"{variant}:")
        model = fit(variant, train, train_labels)
        val_scores[variant] = frame_scores(model, variant, val)
        results[variant] = validation_report(train_ranges, frame_scores(model, variant, train), val_scores[variant])

    comparisons = {}
    if "raw" in val_scores and len(val_scores) > 1:
        print("does adding motion help? (paired, validation)")
        val_ranges = ev.validation_ranges()
        draws = ev.resample_episodes(val_ranges)
        comparisons = {
            f"{variant} minus raw": ev.paired_difference(val_ranges, val_scores[variant], val_scores["raw"], draws)
            for variant in val_scores if variant != "raw"
        }
        for name, estimate in comparisons.items():
            print(f"  {name}: {estimate}")

    name = "video_probe_control_shifted" if args.shift_labels else "video_probe"
    save_run(
        Path("runs") / f"{date.today().isoformat()}_{name}",
        config={"features": str(FEATURES), "variants": args.variants, "C": C, "class_weight": "balanced",
                "shifted_labels": args.shift_labels},
        metrics={"results": results, "comparisons": as_json(comparisons)},
        **{f"val_scores_{v.replace('+', '_')}": s for v, s in val_scores.items()},
    )


if __name__ == "__main__":
    main()
