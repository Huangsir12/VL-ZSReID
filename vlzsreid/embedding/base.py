from __future__ import annotations

import logging
from typing import Protocol

import cv2
import numpy as np

from vlzsreid.core.config import EmbeddingConfig

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalized embeddings with shape (N, dim)."""


class MockEmbedder:
    """Deterministic colour/spatial descriptor for CPU-only tests and demos.

    It is NOT a ReID model. It exists so the M1 plumbing (TID -> GIM ->
    dashboard) can run without torch/CLIP weights.
    """

    name = "mock_color"
    dim = 512 + 48  # 8x8x8 HSV histogram + 4x4 RGB spatial grid

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        for i, image in enumerate(images):
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
            hist = hist.reshape(-1).astype(np.float32)
            hist /= max(1e-6, float(np.linalg.norm(hist)))
            small = cv2.resize(image, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            spatial = small.reshape(-1)
            vec = np.concatenate([hist, spatial], axis=0)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            out[i] = vec
        return out


def build_embedder(config: EmbeddingConfig) -> Embedder:
    if config.backend == "mock":
        logger.info("embedding backend=mock (no model weights)")
        return MockEmbedder()

    try:
        from vlzsreid.embedding.clip_encoder import ClipEmbedder

        embedder = ClipEmbedder(
            model_name=config.model,
            device=config.device,
            batch_size=config.batch_size,
            head_checkpoint=config.head_checkpoint,
            use_safetensors=config.use_safetensors,
            local_files_only=config.local_files_only,
        )
        logger.info("embedding backend=%s dim=%d device=%s", embedder.name, embedder.dim, embedder.device)
        return embedder
    except Exception as exc:  # noqa: BLE001 - optional torch/transformers/model download
        if not config.allow_mock:
            raise
        logger.warning("CLIP embedding unavailable (%s); falling back to MockEmbedder.", exc)
        return MockEmbedder()
