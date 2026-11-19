"""Train the normal-only forecaster on joint signals and score it against the time floor, on validation
or on a proxy transfer split. Only normal episodes are used for training; no failure label is seen.

Run from the repo root:
    python scripts/train_forecaster.py configs/forecast_state_h10.yaml --overfit-one-batch   # sanity check
    python scripts/train_forecaster.py configs/forecast_state_h10.yaml
    python scripts/train_forecaster.py configs/forecast_state_h10.yaml --proxy task          # or --proxy type

Outputs go to runs/<date>_<config name>[_proxy_<name>]/: the config, metrics, the model, the error
scale, and the evaluated episodes' scores.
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
from robovad.forecast import fit_error_scale, forecast_targets, frame_scores, residuals
from robovad.models import WindowMLP
from robovad.proxies import PROXIES
from robovad.report import proxy_report, save_run, validation_report
from robovad.training import TrainConfig, overfit_forecaster_one_batch, predict, train_forecaster
from robovad.windows import Normalizer, WindowSet, joint_features


def score_episodes(model, config: TrainConfig, features: dict[str, np.ndarray], scale: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame forecast-error scores for every episode in `features` (already normalized)."""
    predictions = predict(model, WindowSet(features, config.window), config.device)
    return frame_scores(residuals(predictions, features, config.horizon), scale, config.horizon)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument("--proxy", choices=PROXIES, help="train and evaluate on a proxy transfer split")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    if args.proxy:
        config.name += f"_proxy_{args.proxy}"
        split = PROXIES[args.proxy]()
        train_ranges, eval_episodes = split.train_ranges, split.eval_episodes
    else:
        train_ranges = ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES)
        eval_episodes = rd.load_split("validation")
    torch.manual_seed(config.seed)

    print("loading features")
    train_episodes = list(train_ranges["episode_name"].unique())
    normal = ev.normal_episodes(train_ranges)
    raw = {e: joint_features(e, config.inputs) for e in dict.fromkeys(train_episodes + eval_episodes)}
    normalize = Normalizer.fit([raw[e] for e in normal])
    features = {e: normalize(f) for e, f in raw.items()}
    normal_features = {e: features[e] for e in normal}

    train_set = WindowSet(normal_features, config.window)
    targets = forecast_targets(normal_features, config.horizon)
    model = WindowMLP(train_set.batch(np.arange(1)).shape[1], tuple(config.hidden), config.dropout, out_features=6)

    if args.overfit_one_batch:
        losses = overfit_forecaster_one_batch(model, train_set, targets, config)
        print("overfit one batch, loss every 50 steps:", " ".join(f"{l:.4f}" for l in losses[::50]), f"final {losses[-1]:.4f}")
        return

    print(f"training on {len(normal)} normal episodes ({(~np.isnan(targets).any(axis=1)).sum()} frames), "
          f"horizon {config.horizon}")
    start = time.perf_counter()
    epoch_losses = train_forecaster(model, train_set, targets, config)
    train_seconds = time.perf_counter() - start

    print("scoring")
    normal_predictions = predict(model, train_set, config.device)
    scale = fit_error_scale(residuals(normal_predictions, normal_features, config.horizon))
    train_scores = score_episodes(model, config, {e: features[e] for e in train_episodes}, scale)
    eval_scores = score_episodes(model, config, {e: features[e] for e in eval_episodes}, scale)
    # Train episodes include failure episodes the model never trained on, so this is not an in-sample fit.
    train_name = "train-split episodes (failures unseen in training)"
    if args.proxy:
        results = proxy_report(split.name, split.eval_ranges, eval_scores, train_ranges, train_scores, train_name)
    else:
        results = validation_report(train_ranges, train_scores, eval_scores, train_name)

    run_dir = Path("runs") / f"{date.today().isoformat()}_{config.name}"
    save_run(
        run_dir,
        config=asdict(config),
        metrics={"results": results, "epoch_losses": epoch_losses, "train_seconds": train_seconds,
                 "error_scale": scale.tolist()},
        train_scores=train_scores,  # for scoring failures in training episodes the model never fit (drop-only)
        **{"eval_scores" if args.proxy else "val_scores": eval_scores},
    )
    torch.save(model.state_dict(), run_dir / "model.pt")


if __name__ == "__main__":
    main()
