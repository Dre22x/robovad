"""Training and inference for window classifiers, shared by every supervised model."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from robovad.windows import WindowSet


@dataclass
class TrainConfig:
    """One experiment's settings. Each lives in a YAML file under configs/, the record of what was run."""

    name: str
    inputs: str = "state_action"
    window: int = 30
    hidden: list[int] = field(default_factory=lambda: [128, 64])
    dropout: float = 0.2
    epochs: int = 10
    batch_size: int = 256
    lr: float = 1e-3
    seed: int = 0
    device: str = "cpu"  # a model this small trains faster on CPU than MPS (timed Nov 11)

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainConfig":
        return cls(**yaml.safe_load(Path(path).read_text()))


def shift_labels(labels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Control: roll each episode's labels by half its length.

    The failure rate and which episodes contain failures stay the same, but labels no longer line up
    with events. A model trained on these that still scores well on validation is learning something
    other than failure events: a pipeline leak, or which episodes or tasks contain failures.
    """
    return {episode: np.roll(episode_labels, len(episode_labels) // 2) for episode, episode_labels in labels.items()}


def _loss_function(labels: np.ndarray, device: str) -> nn.Module:
    """Weighted BCE: each failure frame counts (normal frames / failure frames) times, so ignoring
    the rare class isn't a cheap way to a low loss."""
    positives = (labels == 1).sum()
    pos_weight = torch.tensor((labels == 0).sum() / positives, dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_classifier(model: nn.Module, train_set: WindowSet, config: TrainConfig) -> list[float]:
    """Train on every scored frame of `train_set` for a fixed number of epochs. Returns mean loss per epoch."""
    scored = np.flatnonzero(train_set.labels >= 0)
    loss_fn = _loss_function(train_set.labels[scored], config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    rng = np.random.default_rng(config.seed)

    model.to(config.device)
    epoch_losses = []
    for epoch in range(config.epochs):
        model.train()
        order = rng.permutation(scored)
        losses = []
        for start in range(0, len(order), config.batch_size):
            index = order[start:start + config.batch_size]
            loss = _step(model, optimizer, loss_fn, train_set, index, config.device)
            losses.append(loss)
        epoch_losses.append(float(np.mean(losses)))
        print(f"  epoch {epoch + 1}/{config.epochs}: loss {epoch_losses[-1]:.4f}")
    return epoch_losses


def overfit_one_batch(model: nn.Module, train_set: WindowSet, config: TrainConfig, steps: int = 300) -> list[float]:
    """Train repeatedly on one fixed batch, half failure frames. A working model drives its loss near 0."""
    rng = np.random.default_rng(config.seed)
    half = config.batch_size // 2
    index = np.concatenate([
        rng.choice(np.flatnonzero(train_set.labels == 1), half, replace=False),
        rng.choice(np.flatnonzero(train_set.labels == 0), half, replace=False),
    ])
    loss_fn = nn.BCEWithLogitsLoss()  # the batch is already balanced
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    model.to(config.device)
    model.train()
    return [_step(model, optimizer, loss_fn, train_set, index, config.device) for _ in range(steps)]


def _step(model, optimizer, loss_fn, window_set: WindowSet, index: np.ndarray, device: str) -> float:
    x = window_set.batch(index).to(device)
    y = torch.from_numpy(window_set.labels[index].astype(np.float32)).to(device)
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def predict(model: nn.Module, window_set: WindowSet, device: str, batch_size: int = 8192) -> dict[str, np.ndarray]:
    """One score (logit) per frame for every episode in `window_set`."""
    model.to(device)
    model.eval()
    logits = [
        model(window_set.batch(np.arange(start, min(start + batch_size, len(window_set)))).to(device)).cpu().numpy()
        for start in range(0, len(window_set), batch_size)
    ]
    return window_set.by_episode(np.concatenate(logits))
