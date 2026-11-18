"""Train a window MLP on joint signals and score it on validation against the time-in-episode floor.

Run from the repo root:
    python scripts/train_mlp.py configs/mlp_state_action.yaml --overfit-one-batch   # sanity check first
    python scripts/train_mlp.py configs/mlp_state_action.yaml
    python scripts/train_mlp.py configs/mlp_state_action.yaml --shift-labels   # leak control

Outputs go to runs/<date>_<config name>[_control_shifted]/: the config, metrics, the model, and
validation scores (for error analysis and later paired comparisons).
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
from robovad.models import WindowMLP
from robovad.report import save_run, validation_report
from robovad.training import TrainConfig, overfit_one_batch, predict, shift_labels, train_classifier
from robovad.windows import Normalizer, WindowSet, joint_features


def build_window_sets(config: TrainConfig, shifted: bool = False) -> tuple[WindowSet, WindowSet, ev.pd.DataFrame]:
    """Training windows with labels (shifted for the leak control), and validation windows for every
    validation episode."""
    train_episodes = rd.load_split("train")
    val_episodes = rd.load_split("validation")
    train_ranges = ev.scoring_ranges(train_episodes, ev.SEEN_TYPES, ev.UNSEEN_TYPES)
    labels = ev.frame_labels(train_ranges)

    train_features = {e: joint_features(e, config.inputs) for e in train_episodes}
    val_features = {e: joint_features(e, config.inputs) for e in val_episodes}
    normalize = Normalizer.fit(list(train_features.values()))

    train_set = WindowSet(
        {e: normalize(f) for e, f in train_features.items()},
        config.window,
        labels=shift_labels(labels) if shifted else labels,
    )
    val_set = WindowSet({e: normalize(f) for e, f in val_features.items()}, config.window)
    return train_set, val_set, train_ranges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--shift-labels", action="store_true", help="leak control: train on misaligned labels")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    if args.shift_labels:
        config.name += "_control_shifted"
    torch.manual_seed(config.seed)

    print("loading windows")
    train_set, val_set, train_ranges = build_window_sets(config, shifted=args.shift_labels)
    in_features = train_set.batch(np.arange(1)).shape[1]
    model = WindowMLP(in_features, tuple(config.hidden), config.dropout)

    if args.overfit_one_batch:
        losses = overfit_one_batch(model, train_set, config)
        print("overfit one batch, loss every 50 steps:", " ".join(f"{l:.4f}" for l in losses[::50]), f"final {losses[-1]:.4f}")
        return

    print(f"training on {(train_set.labels >= 0).sum()} frames ({(train_set.labels == 1).sum()} failure frames)")
    start = time.perf_counter()
    epoch_losses = train_classifier(model, train_set, config)
    train_seconds = time.perf_counter() - start

    print("scoring")
    train_scores = predict(model, train_set, config.device)
    val_scores = predict(model, val_set, config.device)
    results = validation_report(train_ranges, train_scores, val_scores)

    run_dir = Path("runs") / f"{date.today().isoformat()}_{config.name}"
    save_run(
        run_dir,
        config=asdict(config),
        metrics={"results": results, "epoch_losses": epoch_losses, "train_seconds": train_seconds},
        val_scores=val_scores,
    )
    torch.save(model.state_dict(), run_dir / "model.pt")


if __name__ == "__main__":
    main()
