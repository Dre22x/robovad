"""Reference scores that need no training. Every learned model is read against these."""
from collections.abc import Iterable

import numpy as np

from robovad import data as rd
from robovad.forecast import fit_error_scale, frame_scores


def time_floor_scores(episodes: Iterable[str]) -> dict[str, np.ndarray]:
    """Score each frame by its index t: later in the episode looks more like a failure.

    Uses only the past, as a live detector would; t / T would need the episode's final length
    (decision log, Nov 10).
    """
    return {episode: np.arange(rd.episode_length(episode), dtype=float) for episode in episodes}


def zero_change_scores(episodes: Iterable[str], normal_episodes: Iterable[str], horizon: int) -> dict[str, np.ndarray]:
    """The forecaster's score with an untrained prediction of "no change over `horizon` frames".

    The error is then the true change, scaled per joint by its spread on `normal_episodes` and summed
    squared, exactly as the forecaster scores. This is the forecaster's matched reference: what it gets
    from per-joint scaling and the horizon alone, before learning anything (independent review, Nov 18).
    """
    def change(episode: str) -> np.ndarray:
        state = rd.load_proprio(episode)["state"]
        return state[horizon:] - state[:-horizon]

    scale = fit_error_scale({e: change(e) for e in normal_episodes})
    return frame_scores({e: change(e) for e in episodes}, scale, horizon)


def motion_scores(episodes: Iterable[str], frames: int = 30) -> dict[str, np.ndarray]:
    """Score each frame by how far the measured joint state moved over the last `frames` frames.

    Unscaled, so the large arm joints dominate: it mostly measures arm-sweep speed. Kept as a simple
    reference; zero_change_scores is the matched reference for the forecaster. Frames too early to
    look back score 0.
    """
    scores = {}
    for episode in episodes:
        state = rd.load_proprio(episode)["state"]
        episode_scores = np.zeros(len(state))
        episode_scores[frames:] = np.linalg.norm(state[frames:] - state[:-frames], axis=1)
        scores[episode] = episode_scores
    return scores
