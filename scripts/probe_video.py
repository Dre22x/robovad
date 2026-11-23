"""Linear probes on frozen DINOv2 features: does the video carry a failure signal a linear model can read?

Each sampled frame (10 fps) is described by both cameras' features concatenated (2 x 768). Three variants:
    raw         the features of the frame itself (appearance)
    diff        the change since the previous sampled frame, 0.1 s earlier (a crude stand-in for motion)
    raw+diff    both side by side
A class-balanced logistic regression is fit on training frames and scores every validation frame
(or, with --proxy, fits on a proxy split's training episodes and scores its evaluation episodes).
Frames between samples take the score of the latest sampled frame at or before them, so a score
uses only the past, like the joint-signal models.

Run from the repo root, after scripts/extract_dinov2.py:
    python scripts/probe_video.py
    python scripts/probe_video.py --shift-labels --variants raw   # leak control
    python scripts/probe_video.py --proxy task                    # or --proxy type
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
from robovad.proxies import PROXIES
from robovad.report import as_json, proxy_report, save_run, validation_report
from robovad.training import shift_labels
from robovad.video import FEATURES, VARIANTS, load_features, missing_episodes, to_frames

C = 1.0  # fixed regularization; not tuned, because tuning on 7 positive validation episodes picks noise


def load_split(episodes: list[str]) -> dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]:
    return {episode: load_features(episode) for episode in episodes}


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
        scores[episode] = to_frames(model.decision_function(features[variant]), frame_index, episode)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--shift-labels", action="store_true", help="leak control: train on misaligned labels")
    parser.add_argument("--proxy", choices=PROXIES, help="fit and evaluate on a proxy transfer split")
    args = parser.parse_args()

    if args.proxy:
        split = PROXIES[args.proxy]()
        train_ranges, val_episodes = split.train_ranges, split.eval_episodes
        train_episodes = split.train_episodes
    else:
        train_episodes, val_episodes = rd.load_split("train"), rd.load_split("validation")
        train_ranges = ev.scoring_ranges(train_episodes, ev.SEEN_TYPES, ev.UNSEEN_TYPES)
    missing = missing_episodes(train_episodes + val_episodes)
    if missing:
        raise SystemExit(f"{len(missing)} episodes have no features yet, e.g. {missing[0]}; run extract_dinov2.py")

    train_labels = ev.frame_labels(train_ranges)
    if args.shift_labels:
        train_labels = shift_labels(train_labels)
    train, val = load_split(train_episodes), load_split(val_episodes)

    results, val_scores = {}, {}
    for variant in args.variants:
        print(f"{variant}:")
        model = fit(variant, train, train_labels)
        val_scores[variant] = frame_scores(model, variant, val)
        train_scores = frame_scores(model, variant, train)
        if args.proxy:
            results[variant] = proxy_report(split.name, split.eval_ranges, val_scores[variant], train_ranges, train_scores)
        else:
            results[variant] = validation_report(train_ranges, train_scores, val_scores[variant])

    comparisons = {}
    if "raw" in val_scores and len(val_scores) > 1 and not args.proxy:  # proxy comparisons: compare_video.py
        print("does adding motion help? (paired, validation)")
        val_ranges = ev.validation_ranges()
        draws = ev.resample_episodes(val_ranges)
        comparisons = {
            f"{variant} minus raw": ev.paired_difference(val_ranges, val_scores[variant], val_scores["raw"], draws)
            for variant in val_scores if variant != "raw"
        }
        for name, estimate in comparisons.items():
            print(f"  {name}: {estimate}")

    name = "video_probe" + ("_control_shifted" if args.shift_labels else "") + (f"_proxy_{args.proxy}" if args.proxy else "")
    prefix = "eval_scores" if args.proxy else "val_scores"
    save_run(
        Path("runs") / f"{date.today().isoformat()}_{name}",
        config={"features": str(FEATURES), "variants": args.variants, "C": C, "class_weight": "balanced",
                "shifted_labels": args.shift_labels, "proxy": args.proxy},
        metrics={"results": results, "comparisons": as_json(comparisons)},
        **{f"{prefix}_{v.replace('+', '_')}": s for v, s in val_scores.items()},
    )


if __name__ == "__main__":
    main()
