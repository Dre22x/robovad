"""Training and inference for window models: supervised classifiers and normal-only forecasters."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from robovad.device import get_device
from robovad.windows import WindowSet


@dataclass
class TrainConfig:
    """One experiment's settings. Each lives in a YAML file under configs/, the record of what was run."""

    name: str
    model: str = "mlp"  # "mlp" or "transformer"
    inputs: str = "state_action"
    window: int = 30
    hidden: list[int] = field(default_factory=lambda: [128, 64])
    dropout: float = 0.2
    epochs: int = 10
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0  # decoupled (AdamW) when above 0; 0 trains with plain Adam
    seed: int = 0
    device: str = "cpu"  # "cpu", "mps", "cuda", or "auto" (cuda, then mps, then cpu); the MLP trains faster on CPU than MPS (timed Nov 11)
    horizon: int | None = None  # forecasters only: how many frames ahead to predict
    pca: int | None = None  # video forecasters only: PCA components the features are projected onto
    width: int = 64  # transformer only: token width, encoder layers, attention heads
    layers: int = 2
    heads: int = 4

    def __post_init__(self) -> None:
        if self.device == "auto":
            self.device = get_device().type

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


def _weighted_bce(labels: np.ndarray, device: str) -> nn.Module:
    """Weighted BCE: each failure frame counts (normal frames / failure frames) times, so ignoring
    the rare class isn't a cheap way to a low loss."""
    positives = (labels == 1).sum()
    pos_weight = torch.tensor((labels == 0).sum() / positives, dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_classifier(model: nn.Module, train_set: WindowSet, config: TrainConfig) -> list[float]:
    """Train on every scored frame of `train_set` for a fixed number of epochs. Returns mean loss per epoch."""
    scored = np.flatnonzero(train_set.labels >= 0)
    targets = train_set.labels.astype(np.float32)
    return _fit(model, train_set, targets, scored, _weighted_bce(train_set.labels[scored], config.device), config)


def train_forecaster(model: nn.Module, train_set: WindowSet, targets: np.ndarray, config: TrainConfig) -> list[float]:
    """Regress each window onto its target (one row per frame; NaN rows have no target and are skipped)."""
    valid = np.flatnonzero(~np.isnan(targets).any(axis=1))
    return _fit(model, train_set, targets.astype(np.float32), valid, nn.MSELoss(), config)


def make_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    """Adam, or AdamW (weight decay applied directly to the weights, not through the gradient) when the config
    sets weight decay."""
    if config.weight_decay:
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=config.lr)


def _fit(model, train_set: WindowSet, targets: np.ndarray, index: np.ndarray, loss_fn, config: TrainConfig) -> list[float]:
    """The shared loop: a fixed number of epochs over `index` in shuffled order. Returns mean loss per epoch."""
    optimizer = make_optimizer(model, config)
    rng = np.random.default_rng(config.seed)

    model.to(config.device)
    epoch_losses = []
    for epoch in range(config.epochs):
        model.train()
        order = rng.permutation(index)
        losses = [
            _step(model, optimizer, loss_fn, train_set, targets, order[start:start + config.batch_size], config.device)
            for start in range(0, len(order), config.batch_size)
        ]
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
    targets = train_set.labels.astype(np.float32)
    return _overfit(model, train_set, targets, index, nn.BCEWithLogitsLoss(), config, steps)  # batch already balanced


def overfit_forecaster_one_batch(model: nn.Module, train_set: WindowSet, targets: np.ndarray,
                                 config: TrainConfig, steps: int = 300) -> list[float]:
    """Train repeatedly on one fixed batch of frames that have targets. A working model drives its loss near 0."""
    rng = np.random.default_rng(config.seed)
    valid = np.flatnonzero(~np.isnan(targets).any(axis=1))
    index = rng.choice(valid, config.batch_size, replace=False)
    return _overfit(model, train_set, targets.astype(np.float32), index, nn.MSELoss(), config, steps)


def _overfit(model, train_set, targets, index, loss_fn, config, steps) -> list[float]:
    optimizer = make_optimizer(model, config)
    model.to(config.device)
    model.train()
    return [_step(model, optimizer, loss_fn, train_set, targets, index, config.device) for _ in range(steps)]


def _step(model, optimizer, loss_fn, window_set: WindowSet, targets: np.ndarray, index: np.ndarray, device: str) -> float:
    x = window_set.batch(index).to(device)
    y = torch.from_numpy(targets[index]).to(device)
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def predict(model: nn.Module, window_set: WindowSet, device: str, batch_size: int = 8192) -> dict[str, np.ndarray]:
    """The model's output for every frame of every episode in `window_set`: one logit per frame for a
    classifier, one predicted vector per frame for a forecaster."""
    model.to(device)
    model.eval()
    outputs = [
        model(window_set.batch(np.arange(start, min(start + batch_size, len(window_set)))).to(device)).cpu().numpy()
        for start in range(0, len(window_set), batch_size)
    ]
    return window_set.by_episode(np.concatenate(outputs))
