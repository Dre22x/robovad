"""Train a window classifier (MLP or transformer, set by the config's `model`) on joint signals or frozen
video features, and score it against the time-in-episode floor, on validation or on a proxy transfer split.

Video inputs ("video_raw", "video_diff", "video_raw+diff") are sampled at 10 fps: windows run over samples,
each sample is labeled with its frame's label, and every frame then takes the score of the latest sample at
or before it.

Run from the repo root:
    python scripts/train_mlp.py configs/mlp_state_action.yaml --overfit-one-batch   # sanity check first
    python scripts/train_mlp.py configs/mlp_state_action.yaml
    python scripts/train_mlp.py configs/mlp_state_action.yaml --shift-labels   # leak control
    python scripts/train_mlp.py configs/mlp_state_action.yaml --proxy task     # or --proxy type
    python scripts/train_mlp.py configs/transformer_state.yaml                 # transformer, same pipeline
    python scripts/train_mlp.py configs/transformer_video_raw.yaml             # video features, same pipeline

Outputs go to runs/<date>_<config name>[_seed<n>][_control_shifted][_proxy_<name>]/: the config, metrics, the
model, and the evaluated episodes' scores (for error analysis and later paired comparisons).
"""
import argparse
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import torch

from robovad import data as rd
from robovad import evaluate as ev
from robovad.models import build_classifier
from robovad.proxies import PROXIES
from robovad.report import proxy_report, save_run, validation_report
from robovad.training import TrainConfig, overfit_one_batch, predict, shift_labels, train_classifier
from robovad import video
from robovad.windows import Normalizer, WindowSet, joint_features

VIDEO_PREFIX = "video_"


def load_inputs(episodes, inputs: str, video_folder: Path = video.FEATURES) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Per-episode input rows, and for video the frame number of each row (None for joint signals,
    whose rows are the frames themselves)."""
    if not inputs.startswith(VIDEO_PREFIX):
        return {e: joint_features(e, inputs) for e in episodes}, None
    variant = inputs.removeprefix(VIDEO_PREFIX)
    loaded = {e: video.load_features(e, video_folder) for e in episodes}
    return {e: features[variant] for e, (_, features) in loaded.items()}, {e: index for e, (index, _) in loaded.items()}


def build_window_sets(config: TrainConfig, train_ranges: ev.pd.DataFrame, eval_episodes: list[str],
                      shifted: bool = False, eval_video_folder: Path = video.FEATURES):
    """Training windows labeled from `train_ranges` (shifted for the leak control), and unlabeled
    windows for every evaluated episode. Normalization is fit on the training episodes only.
    Also returns each episode's row-to-frame index for video inputs (None for joint signals)."""
    labels = ev.frame_labels(train_ranges)
    if shifted:
        labels = shift_labels(labels)
    train_features, train_index = load_inputs(labels, config.inputs)
    eval_features, eval_index = load_inputs(eval_episodes, config.inputs, eval_video_folder)
    if train_index is not None:  # label each video sample with its frame's label
        labels = {e: labels[e][train_index[e]] for e in labels}
    normalize = Normalizer.fit(list(train_features.values()))

    train_set = WindowSet({e: normalize(f) for e, f in train_features.items()}, config.window, labels=labels)
    eval_set = WindowSet({e: normalize(f) for e, f in eval_features.items()}, config.window)
    return train_set, eval_set, train_index, eval_index


def to_frames(scores: dict[str, np.ndarray], index: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    """Video scores are per sample; give every frame the latest sample's score. Joint scores pass through."""
    return scores if index is None else {e: video.to_frames(s, index[e], e) for e, s in scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--shift-labels", action="store_true", help="leak control: train on misaligned labels")
    parser.add_argument("--proxy", choices=PROXIES, help="train and evaluate on a proxy transfer split")
    parser.add_argument("--seed", type=int, help="override the config's seed; the run folder gets _seed<n>")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    if args.seed is not None:
        config.seed = args.seed
        config.name += f"_seed{args.seed}"
    if args.shift_labels:
        config.name += "_control_shifted"
    if args.proxy:
        config.name += f"_proxy_{args.proxy}"
        split = PROXIES[args.proxy]()
        train_ranges, eval_episodes = split.train_ranges, split.eval_episodes
    else:
        train_ranges = ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES)
        eval_episodes = rd.load_split("validation")
    torch.manual_seed(config.seed)

    print("loading windows")
    train_set, eval_set, train_index, eval_index = build_window_sets(config, train_ranges, eval_episodes,
                                                                     shifted=args.shift_labels)
    in_features = train_set.batch(np.arange(1)).shape[1]
    model = build_classifier(config, in_features)

    if args.overfit_one_batch:
        losses = overfit_one_batch(model, train_set, config)
        print("overfit one batch, loss every 50 steps:", " ".join(f"{l:.4f}" for l in losses[::50]), f"final {losses[-1]:.4f}")
        return

    unit = "frames" if train_index is None else "video samples"
    print(f"training on {(train_set.labels >= 0).sum()} {unit} ({(train_set.labels == 1).sum()} failure {unit})")
    start = time.perf_counter()
    epoch_losses = train_classifier(model, train_set, config)
    train_seconds = time.perf_counter() - start

    print("scoring")
    train_scores = to_frames(predict(model, train_set, config.device), train_index)
    eval_scores = to_frames(predict(model, eval_set, config.device), eval_index)
    if args.proxy:
        results = proxy_report(split.name, split.eval_ranges, eval_scores, train_ranges, train_scores)
    else:
        results = validation_report(train_ranges, train_scores, eval_scores)

    run_dir = Path("runs") / f"{date.today().isoformat()}_{config.name}"
    save_run(
        run_dir,
        config=asdict(config),
        metrics={"results": results, "epoch_losses": epoch_losses, "train_seconds": train_seconds},
        **{"eval_scores" if args.proxy else "val_scores": eval_scores},
    )
    torch.save(model.state_dict(), run_dir / "model.pt")


if __name__ == "__main__":
    main()
