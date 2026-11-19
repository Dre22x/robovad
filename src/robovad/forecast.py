"""Normal-only forecaster: learn where the arm goes next from normal episodes, then score each frame by
how wrong the prediction for it was (decision log, Nov 18). No failure label is used in training.

The model sees the causal window ending at frame t and predicts how the measured joint state changes
from t to t + horizon. That prediction is judged when frame t + horizon arrives, so frame t + horizon's
score is the error of the prediction made `horizon` frames earlier. The first `horizon` frames of an
episode have no prediction yet and score 0.
"""
import numpy as np

STATE = slice(0, 6)  # joint_features puts the 6 measured joint positions first in every input set


def forecast_targets(features: dict[str, np.ndarray], horizon: int) -> np.ndarray:
    """Per frame t (episodes concatenated, in dict order), state[t + horizon] - state[t] in the
    features' (normalized) units; NaN where t + horizon runs past the episode's end."""
    targets = []
    for episode_features in features.values():
        state = episode_features[:, STATE]
        episode_targets = np.full_like(state, np.nan)
        episode_targets[:-horizon] = state[horizon:] - state[:-horizon]
        targets.append(episode_targets)
    return np.concatenate(targets)


def residuals(predictions: dict[str, np.ndarray], features: dict[str, np.ndarray], horizon: int) -> dict[str, np.ndarray]:
    """Per episode, (T - horizon, 6) prediction errors, row i being the error on frame i + horizon."""
    errors = {}
    for episode, predicted in predictions.items():
        state = features[episode][:, STATE]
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
