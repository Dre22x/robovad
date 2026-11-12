"""Causal windows of joint signals: the input every joint-signal model sees.

Frame t's window is the `window` frames ending at t, so frame t's score uses only the past. The first
frames of an episode are padded by repeating frame 0. Each frame gets exactly one window, and so one
score, which is what the evaluator requires.
"""
from dataclasses import dataclass

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from robovad import data as rd

# Named input sets. "gap" is action minus state: how far the arm is from where it was told to be.
INPUTS = {
    "state_action": ("state", "action", "gap"),
    "state": ("state",),
}


def joint_features(episode: str, inputs: str) -> np.ndarray:
    """Per-frame input channels for one episode, shape (T, C), in the order INPUTS lists them."""
    proprio = rd.load_proprio(episode)
    parts = {
        "state": proprio["state"],
        "action": proprio["action"],
        "gap": proprio["action"] - proprio["state"],
    }
    return np.concatenate([parts[name] for name in INPUTS[inputs]], axis=1)


@dataclass
class Normalizer:
    """Per-channel standardization, fit on training frames only so no other split leaks in."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, features: list[np.ndarray]) -> "Normalizer":
        stacked = np.concatenate(features)
        return cls(stacked.mean(axis=0), stacked.std(axis=0) + 1e-6)

    def __call__(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.std).astype(np.float32)


class WindowSet:
    """Every frame of a set of episodes as a causal window.

    Episodes are padded and stored once in one array; a window is a view into it, so windows are
    only copied when a batch is built.
    """

    def __init__(self, features: dict[str, np.ndarray], window: int, labels: dict[str, np.ndarray] | None = None):
        self.episodes = list(features)
        self.lengths = [len(f) for f in features.values()]
        self.window = window

        padded = [np.concatenate([np.repeat(f[:1], window - 1, axis=0), f]) for f in features.values()]
        offsets = np.cumsum([0] + [len(p) for p in padded[:-1]])
        # The window for frame t of an episode starts `t` rows after that episode's padded block begins,
        # and ends `window - 1` rows later, on frame t itself.
        self.starts = np.concatenate([offset + np.arange(n) for offset, n in zip(offsets, self.lengths)])
        self._views = sliding_window_view(np.concatenate(padded), window, axis=0)  # (rows, C, window)

        self.labels = None if labels is None else np.concatenate([labels[e] for e in self.episodes])

    def __len__(self) -> int:
        return len(self.starts)

    def batch(self, index: np.ndarray) -> torch.Tensor:
        """Windows for the given frame positions, flattened to (len(index), window * C)."""
        windows = self._views[self.starts[index]].transpose(0, 2, 1)  # (B, window, C)
        return torch.from_numpy(windows.reshape(len(index), -1).copy())

    def by_episode(self, values: np.ndarray) -> dict[str, np.ndarray]:
        """Split one value per frame (in this set's order) back into per-episode arrays."""
        return dict(zip(self.episodes, np.split(values, np.cumsum(self.lengths)[:-1])))
