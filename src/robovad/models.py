"""Failure detectors. Each maps a batch of inputs to one logit per example (higher = more failure-like)."""
import torch
from torch import nn


class WindowMLP(nn.Module):
    """A small MLP on a flattened window: no built-in sense of time order, just all its numbers at once.

    out_features=1 gives one logit per window (classifier); more gives a predicted vector (forecaster).
    """

    def __init__(self, in_features: int, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.2,
                 out_features: int = 1):
        super().__init__()
        layers = []
        for width in hidden:
            layers += [nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout)]
            in_features = width
        layers.append(nn.Linear(in_features, out_features))
        self.net = nn.Sequential(*layers)
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.squeeze(-1) if self.out_features == 1 else out
