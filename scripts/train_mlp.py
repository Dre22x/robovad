"""Train a window classifier (MLP or transformer, set by the config's `model`) on joint signals and score it against the time-in-episode floor, on validation
or on a proxy transfer split.

Run from the repo root:
    python scripts/train_mlp.py configs/mlp_state_action.yaml --overfit-one-batch   # sanity check first
    python scripts/train_mlp.py configs/mlp_state_action.yaml
    python scripts/train_mlp.py configs/mlp_state_action.yaml --shift-labels   # leak control
    python scripts/train_mlp.py configs/mlp_state_action.yaml --proxy task     # or --proxy type
    python scripts/train_mlp.py configs/transformer_state.yaml                 # transformer, same pipeline

Outputs go to runs/<date>_<config name>[_control_shifted][_proxy_<name>]/: the config, metrics, the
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
from robovad.windows import Normalizer, WindowSet, joint_features


def build_window_sets(config: TrainConfig, train_ranges: ev.pd.DataFrame, eval_episodes: list[str],
                      shifted: bool = False) -> tuple[WindowSet, WindowSet]:
    """Training windows labeled from `train_ranges` (shifted for the leak control), and unlabeled
    windows for every evaluated episode. Normalization is fit on the training episodes only."""
    labels = ev.frame_labels(train_ranges)
    train_features = {e: joint_features(e, config.inputs) for e in labels}
    eval_features = {e: joint_features(e, config.inputs) for e in eval_episodes}
    normalize = Normalizer.fit(list(train_features.values()))

    train_set = WindowSet(
        {e: normalize(f) for e, f in train_features.items()},
        config.window,
        labels=shift_labels(labels) if shifted else labels,
    )
    eval_set = WindowSet({e: normalize(f) for e, f in eval_features.items()}, config.window)
    return train_set, eval_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--shift-labels", action="store_true", help="leak control: train on misaligned labels")
    parser.add_argument("--proxy", choices=PROXIES, help="train and evaluate on a proxy transfer split")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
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
    train_set, eval_set = build_window_sets(config, train_ranges, eval_episodes, shifted=args.shift_labels)
    in_features = train_set.batch(np.arange(1)).shape[1]
    model = build_classifier(config, in_features)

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
    eval_scores = predict(model, eval_set, config.device)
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
