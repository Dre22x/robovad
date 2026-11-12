"""Failure detectors. Each maps a batch of inputs to one logit per example (higher = more failure-like)."""
import torch
from torch import nn


class WindowMLP(nn.Module):
    """A small MLP on a flattened window: no built-in sense of time order, just all its numbers at once."""

    def __init__(self, in_features: int, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.2):
        super().__init__()
        layers = []
        for width in hidden:
            layers += [nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout)]
            in_features = width
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
