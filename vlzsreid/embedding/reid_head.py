from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFace(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, margin: float = 0.3, scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.margin = float(margin)
        self.scale = float(scale)

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(features), F.normalize(self.weight))
        if labels is None:
            return cosine * self.scale
        theta = torch.acos(cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        target = theta + self.margin
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).bool()
        logits = cosine.clone()
        logits[one_hot] = torch.cos(target)[one_hot]
        return logits * self.scale


class ReIDHead(nn.Module):
    """Projection head trained on frozen CLIP features.

    Used both for training (with ArcFace classifier) and inference (features
    only). Keeping the CLIP backbone frozen makes site adaptation cheap and
    stable on small datasets.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int = 512,
        num_classes: int = 0,
        arc_margin: float = 0.3,
        arc_scale: float = 30.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.classifier: ArcFace | None = None
        if num_classes > 0:
            self.classifier = ArcFace(out_dim, num_classes, margin=arc_margin, scale=arc_scale)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.bn2(x)
        return x

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        features = self.forward_features(x)
        if self.classifier is None:
            return F.normalize(features, dim=-1)
        return self.classifier(features, labels)


def save_head(
    path: str | Path,
    model: ReIDHead,
    *,
    clip_model: str,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "in_dim": model.in_dim,
        "hidden_dim": model.hidden_dim,
        "out_dim": model.out_dim,
        "num_classes": 0,
        "clip_model": clip_model,
        "arch": "reid_head_v1",
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_head(path: str | Path, device: str = "cpu") -> tuple[ReIDHead, dict[str, Any]]:
    payload = torch.load(str(path), map_location="cpu")
    model = ReIDHead(
        in_dim=int(payload["in_dim"]),
        hidden_dim=int(payload.get("hidden_dim", 512)),
        out_dim=int(payload.get("out_dim", 512)),
        num_classes=0,
    )
    state = payload["state_dict"]
    # Classifier weights are not needed for inference.
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model, payload
