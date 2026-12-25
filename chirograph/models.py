"""SigNet (the 2017 baseline) and StrokeMatch (ours).

Both expose ``embed(images) -> dict of tensors`` and ``score(a, b) -> logits`` where a
higher score means "more likely the same writer", so training and evaluation share code.
"""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

Embedding = dict[str, Tensor]


def take(embedding: Embedding, index: Tensor) -> Embedding:
    return {k: v[index] for k, v in embedding.items()}


class LocalResponseNorm(nn.Module):
    """AlexNet LRN over 5 channels. ``nn.LocalResponseNorm`` uses 3-D pooling, which crawls on MPS."""

    def forward(self, x: Tensor) -> Tensor:
        squares = F.pad(x * x, (0, 0, 0, 0, 2, 2))
        total = sum(squares[:, i : i + x.shape[1]] for i in range(5))
        return x * (2 + 1e-4 * total / 5).pow(-0.75)


class SigNet(nn.Module):
    """Dey et al. 2017 (arXiv:1707.02131). Score is the negative embedding distance.

    One change: the first convolution uses stride 4 instead of 1. At stride 1 it trains at
    under 4 images/s on an M1, about 40 minutes per epoch. Treat this as a control trained on
    our data, and the paper's own reported numbers as the figures to beat.
    """

    input_size = (155, 220)

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 96, 11, stride=4), nn.ReLU(), LocalResponseNorm(), nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(), LocalResponseNorm(), nn.MaxPool2d(3, 2), nn.Dropout2d(0.3),
            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(3, 2), nn.Dropout2d(0.3),
        )  # fmt: skip
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 3 * 5, 1024), nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, 128)
        )
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def embed(self, images: Tensor) -> Embedding:
        images = F.interpolate(images, self.input_size, mode="bilinear", align_corners=False)
        return {"global": self.head(self.features(images / images.std()))}

    def score(self, a: Embedding, b: Embedding) -> Tensor:
        return -F.pairwise_distance(a["global"], b["global"])


class StrokeMatch(nn.Module):
    """ImageNet ResNet-18 with a global embedding and local stroke matching.

    A skilled forgery gets the overall shape right and the local strokes wrong, which a
    single pooled vector averages away. So every inked patch of one signature also looks for
    its best counterpart near the same place in the other, and the mean agreement (both
    directions) is combined with the global similarity into one calibrated logit.
    """

    def __init__(self, pretrained: bool = True, dim: int = 256, local_dim: int = 128, use_local: bool = True) -> None:
        super().__init__()
        self.use_local = use_local
        self.backbone = timm.create_model(
            "resnet18.a1_in1k", pretrained=pretrained, in_chans=1, features_only=True, out_indices=(3, 4)
        )
        mid, top = self.backbone.feature_info.channels()
        self.global_head = nn.Sequential(nn.BatchNorm1d(top), nn.Dropout(0.2), nn.Linear(top, dim))
        self.local_head = nn.Sequential(nn.Conv2d(mid, local_dim, 1, bias=False), nn.BatchNorm2d(local_dim))
        self.gem_power = nn.Parameter(torch.tensor(3.0))
        self.locality = nn.Parameter(torch.tensor([3.0, 3.0]))  # how fast a match decays with row / column shift
        self.sharpness = nn.Parameter(torch.tensor(10.0))
        self.weights = nn.Parameter(torch.tensor([6.0, 6.0]))  # global, local
        self.bias = nn.Parameter(torch.tensor(-6.0))

    def embed(self, images: Tensor) -> Embedding:
        mid, top = self.backbone((images - 0.08) / 0.25)
        power = self.gem_power.clamp(1, 8)
        pooled = top.clamp(min=1e-4).pow(power).mean((2, 3)).pow(1 / power)
        local = F.normalize(self.local_head(mid), dim=1).flatten(2).transpose(1, 2)
        ink = F.adaptive_avg_pool2d(images, mid.shape[2:]).flatten(1)
        return {"global": F.normalize(self.global_head(pooled), dim=1), "local": local, "ink": (ink > 0.02).float()}

    def _position_penalty(self, tokens: int, device: torch.device) -> Tensor:
        rows, cols = 6, tokens // 6
        y, x = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        y, x = y.flatten().to(device) / rows, x.flatten().to(device) / rows  # same unit on both axes
        dy, dx = (y[:, None] - y[None]) ** 2, (x[:, None] - x[None]) ** 2
        row_decay, col_decay = F.softplus(self.locality)
        return row_decay * dy + col_decay * dx

    def match(self, a: Embedding, b: Embedding) -> tuple[Tensor, Tensor]:
        """Per-patch agreement of a with b and of b with a, each (pairs, tokens) in [-1, 1]."""
        similarity = a["local"] @ b["local"].transpose(1, 2)
        logits = self.sharpness.clamp(1, 50) * (similarity - self._position_penalty(similarity.shape[1], similarity.device))
        forward = logits.masked_fill(b["ink"][:, None] == 0, -1e4).softmax(2)
        backward = logits.masked_fill(a["ink"][:, :, None] == 0, -1e4).softmax(1)
        return (forward * similarity).sum(2), (backward * similarity).sum(1)

    def score(self, a: Embedding, b: Embedding) -> Tensor:
        weight_global, weight_local = F.softplus(self.weights)
        logit = self.bias + weight_global * (a["global"] * b["global"]).sum(1)
        if self.use_local:
            forward, backward = self.match(a, b)
            mean = lambda agree, ink: (agree * ink).sum(1) / ink.sum(1).clamp(min=1)
            logit = logit + weight_local * (mean(forward, a["ink"]) + mean(backward, b["ink"])) / 2
        return logit


MODELS = {
    "signet": SigNet,
    "strokematch": StrokeMatch,
    "strokematch-global": lambda **kw: StrokeMatch(use_local=False, **kw),
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
