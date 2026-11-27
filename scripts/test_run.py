"""The test run: the only code that scores models on the official test populations.

For every finalist, each seed's saved model is reloaded with its training-time normalization rebuilt from the
training split exactly as its training script built it; all test episodes are scored; scores are averaged over
seeds; two rank-average fusions are formed; and the four official populations (data/RoboVAD/evaluation/) are
evaluated, pooled and within failure episodes, with each seed's AUC, the seed-averaged AUC, and the paired
comparisons the written predictions name.

Modes:
    --dry-run   allowed before the freeze. Checks the pipeline without scoring any model on test:
                (1) the rebuilt pipeline reproduces every saved validation score file; (2) every test episode's
                inputs load with the right length; (3) the evaluation runs end to end on random scores
                (every model and reference replaced by random numbers).
    --unseal    the real run; refused before FREEZE.

Run from the repo root:
    python scripts/test_run.py --dry-run
    python scripts/test_run.py --unseal
"""
import argparse
import json
from dataclasses import fields
from datetime import date
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from robovad import data as rd
from robovad import evaluate as ev
from robovad import video
from robovad.baselines import time_floor_scores, zero_change_scores
from robovad.forecast import forecaster_inputs, zero_change
from robovad.models import WindowMLP, build_classifier
from robovad.report import as_json, save_run
from robovad.training import TrainConfig, predict
from robovad.windows import joint_features
from train_forecaster import score_episodes
from train_mlp import build_window_sets, to_frames

FREEZE = date(2026, 11, 29)
TEST_FEATURES = Path("features/dinov2_vits14_test")
POPULATIONS = ("in_domain", "cross_anomaly", "cross_task", "cross_task+anomaly")

# Finalist -> (kind, run folder per seed). Seed 0 is the original validation run; every one trained on the
# full training split, so its saved model is the one scored on test.
FINALISTS = {
    "joint transformer state": ("classifier", ["runs/2026-11-22_transformer_state",
                                               "runs/2026-11-26_transformer_state_seed1",
                                               "runs/2026-11-26_transformer_state_seed2"]),
    "joint transformer state_action": ("classifier", ["runs/2026-11-22_transformer_state_action",
                                                      "runs/2026-11-26_transformer_state_action_seed1",
                                                      "runs/2026-11-26_transformer_state_action_seed2"]),
    "video transformer raw": ("classifier", ["runs/2026-11-23_transformer_video_raw",
                                             "runs/2026-11-26_transformer_video_raw_seed1",
                                             "runs/2026-11-26_transformer_video_raw_seed2"]),
    "video transformer raw_diff": ("classifier", ["runs/2026-11-23_transformer_video_raw_diff",
                                                  "runs/2026-11-26_transformer_video_raw_diff_seed1",
                                                  "runs/2026-11-26_transformer_video_raw_diff_seed2"]),
    **{f"forecast {inputs} h{h}": ("forecaster", [f"runs/2026-11-18_forecast_{inputs}_h{h}",
                                                   f"runs/2026-11-26_forecast_{inputs}_h{h}_seed1",
                                                   f"runs/2026-11-26_forecast_{inputs}_h{h}_seed2"])
       for inputs in ("state", "state_action") for h in (10, 30)},
    **{f"forecast video_raw h{h}": ("forecaster", [f"runs/2026-11-26_forecast_video_raw_h{h}",
                                                    f"runs/2026-11-26_forecast_video_raw_h{h}_seed1",
                                                    f"runs/2026-11-26_forecast_video_raw_h{h}_seed2"])
       for h in (3, 10)},
}
VIDEO_FORECAST_CONFIG = "configs/forecast_video_raw_h3.yaml"  # inputs and pca for the video zero-change reference

# Rank-average fusions of seed-averaged scores (decision log, Nov 26).
FUSIONS = {
    "fusion F1 (joint transformer state + forecast state_action h30)": ("joint transformer state", "forecast state_action h30"),
    "fusion F2 (joint transformer state + video transformer raw)": ("joint transformer state", "video transformer raw"),
}
F1, F2 = FUSIONS

# (a, b): paired a minus b; the comparisons the written test predictions name, plus every model vs its references.
COMPARISONS = [
    ("joint transformer state", "video transformer raw"),
    ("joint transformer state_action", "video transformer raw"),
    ("video transformer raw_diff", "video transformer raw"),
    ("joint transformer state_action", "joint transformer state"),
    ("forecast state_action h30", "joint transformer state"),
    ("forecast state_action h30", "joint transformer state_action"),
    ("forecast state_action h10", "forecast state h10"),
    ("forecast state_action h30", "forecast state h30"),
    ("forecast video_raw h3", "forecast state h10"),  # video vs joint forecaster at the same horizon in seconds
    ("forecast video_raw h10", "forecast state h30"),
    (F1, "joint transformer state"),
    (F1, "forecast state_action h30"),
    (F2, "joint transformer state"),
    (F2, "video transformer raw"),
] + [(name, "floor") for name in [*FINALISTS, *FUSIONS]] + [
    (f"forecast {inputs} h{h}", f"zero-change h{h}") for inputs in ("state", "state_action") for h in (10, 30)
] + [(f"forecast video_raw h{h}", f"video zero-change h{h}") for h in (3, 10)]


def load_config(run: str) -> TrainConfig:
    stored = json.loads((Path(run) / "config.json").read_text())
    return TrainConfig(**{f.name: stored[f.name] for f in fields(TrainConfig) if f.name in stored})


def full_train_ranges():
    return ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES)


def score_classifier(run: str, episodes: list[str], video_folder: Path) -> dict[str, np.ndarray]:
    """A saved classifier's per-frame scores, with the normalization train_mlp.py fit on the training split."""
    config = load_config(run)
    train_set, eval_set, _, eval_index = build_window_sets(config, full_train_ranges(), episodes,
                                                           eval_video_folder=video_folder)
    model = build_classifier(config, train_set.batch(np.arange(1)).shape[1])
    model.load_state_dict(torch.load(Path(run) / "model.pt", map_location="cpu"))
    return to_frames(predict(model, eval_set, config.device), eval_index)


def score_forecaster(run: str, episodes: list[str], video_folder: Path) -> dict[str, np.ndarray]:
    """A saved forecaster's per-frame scores, with the inputs and error scale train_forecaster.py built."""
    config = load_config(run)
    features, _, target, index = forecaster_inputs(config.inputs, config.pca, full_train_ranges(), episodes, video_folder)
    width = features[episodes[0]].shape[1]
    model = WindowMLP(config.window * width, tuple(config.hidden), config.dropout,
                      out_features=features[episodes[0]][:, target].shape[1])
    model.load_state_dict(torch.load(Path(run) / "model.pt", map_location="cpu"))
    scale = np.array(json.loads((Path(run) / "metrics.json").read_text())["error_scale"])
    return score_episodes(model, config, {e: features[e] for e in episodes}, scale, target, index)


def score(kind: str, run: str, episodes: list[str], video_folder: Path) -> dict[str, np.ndarray]:
    scorer = score_classifier if kind == "classifier" else score_forecaster
    return scorer(run, episodes, video_folder)


def video_zero_change(episodes: list[str], horizon: int, video_folder: Path, train_ranges=None) -> dict[str, np.ndarray]:
    """The video forecaster's matched reference: no change, in its own PCA space, held to frames."""
    config = TrainConfig.from_yaml(VIDEO_FORECAST_CONFIG)
    train_ranges = full_train_ranges() if train_ranges is None else train_ranges
    features, normal, target, index = forecaster_inputs(config.inputs, config.pca, train_ranges, episodes, video_folder)
    scores = zero_change({e: features[e] for e in [*normal, *episodes]}, normal, horizon, target)
    return to_frames({e: scores[e] for e in episodes}, {e: index[e] for e in episodes})


def rank_average(models: list[dict[str, np.ndarray]], episodes: list[str]) -> dict[str, np.ndarray]:
    """Each model's scores ranked over all frames of `episodes` (scaled to 0-1), then averaged per frame."""
    lengths = [len(models[0][e]) for e in episodes]
    ranks = [rankdata(np.concatenate([m[e] for e in episodes])) / sum(lengths) for m in models]
    return dict(zip(episodes, np.split(np.mean(ranks, axis=0), np.cumsum(lengths)[:-1])))


def seed_average(per_seed: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Each frame's score averaged over seeds, after standardizing each seed's scores over all frames, so a seed
    with a wider score range doesn't dominate."""
    standardized = []
    for scores in per_seed:
        stacked = np.concatenate(list(scores.values()))
        mean, std = stacked.mean(), stacked.std() + 1e-12
        standardized.append({e: (s - mean) / std for e, s in scores.items()})
    return {e: np.mean([s[e] for s in standardized], axis=0) for e in per_seed[0]}


def both_levels(fn, ranges, *scores) -> dict[str, ev.Estimate]:
    failure_ranges = ev.failure_episode_ranges(ranges)
    return {"micro": fn(ranges, *scores, ev.resample_episodes(ranges)),
            "failure episodes": fn(failure_ranges, *scores, ev.resample_episodes(failure_ranges))}


def check_rebuild() -> None:
    """Rescore validation with the rebuilt pipeline and compare with every saved validation score file."""
    validation = rd.load_split("validation")
    for name, (kind, runs) in FINALISTS.items():
        for run in runs:
            saved = dict(np.load(Path(run) / "val_scores.npz"))
            rebuilt = score(kind, run, validation, video.FEATURES)
            worst = max(np.abs(rebuilt[e] - saved[e]).max() for e in validation)
            print(f"rebuild {run}: max |rebuilt - saved| = {worst:.2e}", flush=True)
            assert worst < 1e-3, f"{run}: the rebuilt pipeline does not reproduce its saved validation scores"


def check_test_inputs(episodes: list[str]) -> None:
    """Every test episode's joint signals and video features exist and cover the episode."""
    missing = video.missing_episodes(episodes, TEST_FEATURES)
    assert not missing, f"{len(missing)} test episodes have no features, e.g. {missing[0]}"
    for episode in episodes:
        n = rd.episode_length(episode)
        assert len(joint_features(episode, "state_action")) == n, episode
        index, _ = video.load_features(episode, TEST_FEATURES)
        assert np.array_equal(index, np.arange(0, n, 3)), episode
    print(f"test inputs: {len(episodes)} episodes, joint signals and video features complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="check the pipeline on random scores (allowed before the freeze)")
    mode.add_argument("--unseal", action="store_true", help=f"the real test run (refused before {FREEZE})")
    args = parser.parse_args()
    if args.unseal and date.today() < FREEZE:
        raise SystemExit(f"the test set stays sealed until {FREEZE}; use --dry-run")

    episodes = sorted(set().union(*(ev.official_ranges(p)["episode_name"] for p in POPULATIONS)))
    normal_train = ev.normal_episodes(full_train_ranges())
    if args.dry_run:
        check_rebuild()
        check_test_inputs(episodes)
        rng = np.random.default_rng(0)
        random = lambda: {e: rng.standard_normal(rd.episode_length(e)) for e in episodes}
        per_seed = {name: [random() for _ in runs] for name, (_, runs) in FINALISTS.items()}
        references = {"floor": random(), **{f"zero-change h{h}": random() for h in (10, 30)},
                      **{f"video zero-change h{h}": random() for h in (3, 10)}}
    else:
        per_seed = {name: [score(kind, run, episodes, TEST_FEATURES) for run in runs]
                    for name, (kind, runs) in FINALISTS.items()}
        references = {"floor": time_floor_scores(episodes),
                      **{f"zero-change h{h}": zero_change_scores(episodes, normal_train, h) for h in (10, 30)},
                      **{f"video zero-change h{h}": video_zero_change(episodes, h, TEST_FEATURES) for h in (3, 10)}}
    models = {name: seed_average(scores) for name, scores in per_seed.items()} | references

    results = {}

    def record(key: str, estimates: dict[str, ev.Estimate]) -> None:
        results[key] = as_json(estimates)
        print(f"{key}: micro {estimates['micro']} | failure episodes {estimates['failure episodes']}", flush=True)

    for population in POPULATIONS:
        ranges = ev.official_ranges(population)
        population_episodes = list(ranges["episode_name"].unique())
        for fusion, parts in FUSIONS.items():  # ranks are taken within each population
            models[fusion] = rank_average([models[part] for part in parts], population_episodes)
        for name, scores in models.items():
            record(f"{population}: {name}", both_levels(ev.auc_interval, ranges, scores))
            for seed, seed_scores in enumerate(per_seed.get(name, [])):
                record(f"{population}: {name}, seed run {seed}", both_levels(ev.auc_interval, ranges, seed_scores))
        for a, b in COMPARISONS:
            record(f"{population}: {a} minus {b}", both_levels(ev.paired_difference, ranges, models[a], models[b]))

    name = "test_dry_run" if args.dry_run else "test_run"
    save_run(Path("runs") / f"{date.today().isoformat()}_{name}",
             config={"finalists": FINALISTS, "comparisons": COMPARISONS, "populations": POPULATIONS,
                     "seed_average": "per-seed standardization over all frames, then the mean"},
             metrics=results,
             **({} if args.dry_run else {f"test_scores_{n.replace(' ', '_')}": s for n, s in models.items()
                                         if n not in FUSIONS}))  # fusions are per population; rebuilt from these


if __name__ == "__main__":
    main()
