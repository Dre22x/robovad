"""Normal-only forecaster: learn where the arm goes next from normal episodes, then score each frame by
how wrong the prediction for it was (decision log, Nov 18). No failure label is used in training.

The model sees the causal window ending at frame t and predicts how the measured joint state changes
from t to t + horizon. That prediction is judged when frame t + horizon arrives, so frame t + horizon's
score is the error of the prediction made `horizon` frames earlier. The first `horizon` frames of an
episode have no prediction yet and score 0.
"""
import numpy as np
import pandas as pd

from robovad import evaluate as ev
from robovad import video
from robovad.windows import Normalizer, joint_features

STATE = slice(0, 6)  # joint_features puts the 6 measured joint positions first in every input set
ALL = slice(None)  # video: every PCA component is forecast


def forecast_targets(features: dict[str, np.ndarray], horizon: int, target: slice = STATE) -> np.ndarray:
    """Per row t (episodes concatenated, in dict order), x[t + horizon] - x[t] for the target columns, in the
    features' (normalized) units; NaN where t + horizon runs past the episode's end."""
    targets = []
    for episode_features in features.values():
        state = episode_features[:, target]
        episode_targets = np.full_like(state, np.nan)
        episode_targets[:-horizon] = state[horizon:] - state[:-horizon]
        targets.append(episode_targets)
    return np.concatenate(targets)


def residuals(predictions: dict[str, np.ndarray], features: dict[str, np.ndarray], horizon: int,
              target: slice = STATE) -> dict[str, np.ndarray]:
    """Per episode, (T - horizon, targets) prediction errors, row i being the error on row i + horizon."""
    errors = {}
    for episode, predicted in predictions.items():
        state = features[episode][:, target]
        errors[episode] = (state[horizon:] - state[:-horizon]) - predicted[:-horizon]
    return errors


def fit_error_scale(errors: dict[str, np.ndarray]) -> np.ndarray:
    """Each joint's typical error on normal training frames, so no joint dominates the score."""
    return np.concatenate(list(errors.values())).std(axis=0) + 1e-6


def frame_scores(errors: dict[str, np.ndarray], scale: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """One score per frame: the scaled squared error summed over joints, placed on the predicted frame."""
    scores = {}
    for episode, episode_errors in errors.items():
        episode_scores = np.zeros(len(episode_errors) + horizon)
        episode_scores[horizon:] = ((episode_errors / scale) ** 2).sum(axis=1)
        scores[episode] = episode_scores
    return scores


def zero_change(features: dict[str, np.ndarray], normal: list[str], horizon: int, target: slice = STATE) -> dict[str, np.ndarray]:
    """The forecaster's score with an untrained "no change" prediction, computed on the forecaster's own features
    (for joints this equals baselines.zero_change_scores: per-column scaling cancels the normalization)."""
    change = lambda f: f[horizon:, target] - f[:-horizon, target]
    scale = fit_error_scale({e: change(features[e]) for e in normal})
    return frame_scores({e: change(f) for e, f in features.items()}, scale, horizon)


def forecaster_inputs(inputs: str, pca: int | None, train_ranges: pd.DataFrame, episodes: list[str],
                      video_folder=video.FEATURES):
    """Everything a forecaster needs, built the same way for training and for the test run.

    Joint inputs: the per-frame channels, standardized on normal training episodes; the target is the joint state.
    Video inputs ("video_raw"): DINOv2 samples standardized on normal training samples, projected onto the first
    `pca` principal components of those samples, and standardized again; the target is every component.
    Returns (features per episode for the normal training episodes and `episodes`, the normal episodes, the
    target columns, and each episode's sample frame numbers for video or None for joints).
    """
    normal = ev.normal_episodes(train_ranges)
    wanted = list(dict.fromkeys(normal + list(episodes)))
    if not inputs.startswith("video_"):
        raw = {e: joint_features(e, inputs) for e in wanted}
        normalize = Normalizer.fit([raw[e] for e in normal])
        return {e: normalize(f) for e, f in raw.items()}, normal, STATE, None

    variant = inputs.removeprefix("video_")
    folder_of = lambda e: video.FEATURES if e in normal else video_folder
    loaded = {e: video.load_features(e, folder_of(e)) for e in wanted}
    raw = {e: features[variant] for e, (_, features) in loaded.items()}
    normalize = Normalizer.fit([raw[e] for e in normal])
    normal_samples = np.concatenate([normalize(raw[e]) for e in normal])
    mean = normal_samples.mean(axis=0)
    components = np.linalg.svd(normal_samples - mean, full_matrices=False)[2][:pca]
    project = lambda f: (normalize(f) - mean) @ components.T
    rescale = Normalizer.fit([project(raw[e]) for e in normal])
    features = {e: rescale(project(f)) for e, f in raw.items()}
    return features, normal, ALL, {e: index for e, (index, _) in loaded.items()}
