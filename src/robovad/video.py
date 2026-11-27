"""Frozen DINOv2 video features: loading, and mapping sampled-frame scores back to every frame.

Features exist for every third frame (10 fps). Each sample is both cameras' features concatenated
(2 x 768). Variants:
    raw         the features of the sample itself (appearance)
    diff        the change since the previous sample, 0.1 s earlier (a crude stand-in for motion)
    raw+diff    both side by side
"""
from pathlib import Path

import numpy as np

from robovad import data as rd

FEATURES = Path("features/dinov2_vits14")
VARIANTS = ("raw", "diff", "raw+diff")


def load_features(episode: str, folder: Path = FEATURES) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sampled frame numbers and each variant's features for one episode, shape (samples, C)."""
    stored = np.load(folder / f"{episode}.npz")
    raw = np.concatenate([stored["left"], stored["right"]], axis=1).astype(np.float32)
    diff = np.diff(raw, axis=0, prepend=raw[:1])  # first sample: no earlier frame, so no change
    return stored["frame_index"], {"raw": raw, "diff": diff, "raw+diff": np.concatenate([raw, diff], axis=1)}


def missing_episodes(episodes: list[str], folder: Path = FEATURES) -> list[str]:
    return [e for e in episodes if not (folder / f"{e}.npz").exists()]


def to_frames(sample_scores: np.ndarray, frame_index: np.ndarray, episode: str) -> np.ndarray:
    """One score per frame: each frame takes the score of the latest sample at or before it, so a
    score uses only the past."""
    latest_sample = np.searchsorted(frame_index, np.arange(rd.episode_length(episode)), side="right") - 1
    return sample_scores[latest_sample]
