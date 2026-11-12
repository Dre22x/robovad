"""Train a window MLP on joint signals and score it on validation against the time-in-episode floor.

Run from the repo root:
    python scripts/train_mlp.py configs/mlp_state_action.yaml --overfit-one-batch   # sanity check first
    python scripts/train_mlp.py configs/mlp_state_action.yaml

Outputs go to runs/<date>_<config name>/: the config, metrics, the model, and validation scores
(for error analysis and later paired comparisons).
"""
import argparse
import json
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import torch

from robovad import data as rd
from robovad import evaluate as ev
from robovad.baselines import time_floor_scores
from robovad.models import WindowMLP
from robovad.training import TrainConfig, overfit_one_batch, predict, train_classifier
from robovad.windows import Normalizer, WindowSet, joint_features


def build_window_sets(config: TrainConfig) -> tuple[WindowSet, WindowSet, ev.pd.DataFrame]:
    """Training windows with labels, and validation windows for every validation episode."""
    train_episodes = rd.load_split("train")
    val_episodes = rd.load_split("validation")
    train_ranges = ev.scoring_ranges(train_episodes, ev.SEEN_TYPES, ev.UNSEEN_TYPES)

    train_features = {e: joint_features(e, config.inputs) for e in train_episodes}
    val_features = {e: joint_features(e, config.inputs) for e in val_episodes}
    normalize = Normalizer.fit(list(train_features.values()))

    train_set = WindowSet(
        {e: normalize(f) for e, f in train_features.items()},
        config.window,
        labels=ev.frame_labels(train_ranges),
    )
    val_set = WindowSet({e: normalize(f) for e, f in val_features.items()}, config.window)
    return train_set, val_set, train_ranges


def evaluate_run(train_scores, val_scores, train_ranges) -> dict:
    """Validation AUC, the paired difference against the floor, the not-dropped check, and train AUC."""
    val_ranges = ev.validation_ranges()
    draws = ev.resample_episodes(val_ranges)
    floor = time_floor_scores(val_ranges["episode_name"].unique())
    estimates = {
        "validation": ev.auc_interval(val_ranges, val_scores, draws),
        "validation minus floor": ev.paired_difference(val_ranges, val_scores, floor, draws),
        "validation, not-dropped check": ev.auc_interval(ev.validation_not_dropped_ranges(), val_scores),
        "train": ev.auc_interval(train_ranges, train_scores),
    }
    for name, estimate in estimates.items():
        print(f"  {name}: {estimate}")
    return {name: {"auc": e.value, "low": e.low, "high": e.high} for name, e in estimates.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    torch.manual_seed(config.seed)

    print("loading windows")
    train_set, val_set, train_ranges = build_window_sets(config)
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
    results = evaluate_run(train_scores, val_scores, train_ranges)

    run_dir = Path("runs") / f"{date.today().isoformat()}_{config.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(
        {"results": results, "epoch_losses": epoch_losses, "train_seconds": train_seconds}, indent=2))
    torch.save(model.state_dict(), run_dir / "model.pt")
    np.savez_compressed(run_dir / "val_scores.npz", **val_scores)
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
