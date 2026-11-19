"""Reference scores that need no training. Every learned model is read against these."""
from collections.abc import Iterable

import numpy as np

from robovad import data as rd


def time_floor_scores(episodes: Iterable[str]) -> dict[str, np.ndarray]:
    """Score each frame by its index t: later in the episode looks more like a failure.

    Uses only the past, as a live detector would; t / T would need the episode's final length
    (decision log, Nov 10).
    """
    return {episode: np.arange(rd.episode_length(episode), dtype=float) for episode in episodes}


def motion_scores(episodes: Iterable[str], frames: int = 30) -> dict[str, np.ndarray]:
    """Score each frame by how far the measured joint state moved over the last `frames` frames.

    The reference for the normal-only forecaster: its error partly measures motion, so it has to beat
    plain motion to show it learned what normal behavior looks like (decision log, Nov 18). Frames too
    early to look back score 0.
    """
    scores = {}
    for episode in episodes:
        state = rd.load_proprio(episode)["state"]
        episode_scores = np.zeros(len(state))
        episode_scores[frames:] = np.linalg.norm(state[frames:] - state[:-frames], axis=1)
        scores[episode] = episode_scores
    return scores
