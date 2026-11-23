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


class WindowTransformer(nn.Module):
    """A small transformer encoder over the frames of a window: each frame is a token, so the model
    knows time order (learned position embeddings) and can attend from any frame to any other.

    Takes the same flattened (B, window * C) input as WindowMLP and reshapes it to (B, window, C).
    The output at the last token (the scored frame) gives one logit per window, exactly as WindowMLP does.
    No causal mask: attention is bidirectional within the window. That is still causal per frame, because
    the window ends on the scored frame. But with more than one layer a mask would change the model, since
    earlier tokens' first-layer states would then not see later frames (corrected Nov 23; the Nov 22 log
    said a mask would change nothing that is scored).
    """

    def __init__(self, channels: int, window: int, width: int = 64, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.channels, self.window = channels, window
        self.embed = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.zeros(1, window, width))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2 * width, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x.view(-1, self.window, self.channels)) + self.position
        return self.head(self.norm(self.encoder(tokens)[:, -1])).squeeze(-1)


def build_classifier(config, in_features: int) -> nn.Module:
    """The classifier a TrainConfig names: "mlp" (WindowMLP) or "transformer" (WindowTransformer)."""
    if config.model == "mlp":
        return WindowMLP(in_features, tuple(config.hidden), config.dropout)
    if config.model == "transformer":
        return WindowTransformer(in_features // config.window, config.window, config.width, config.layers,
                                 config.heads, config.dropout)
    raise ValueError(f"unknown model {config.model!r}")
