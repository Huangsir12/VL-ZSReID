from __future__ import annotations

import logging
import os
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ClipEmbedder:
    """HuggingFace CLIP image encoder (ViT-B/32 default, ViT-L/14 optional)."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
        batch_size: int = 8,
        head_checkpoint: str | None = None,
        use_safetensors: bool | None = None,
        local_files_only: bool = False,
    ):
        import torch  # lazy optional dependency
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._Image = Image
        self.name = f"clip:{model_name.rsplit('/', 1)[-1]}"
        self.batch_size = max(1, int(batch_size))

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; using CPU for CLIP.")
            device = "cpu"
        self.device = device

        is_local = os.path.isdir(model_name)
        if is_local:
            local_files_only = True
            has_safe = os.path.isfile(os.path.join(model_name, "model.safetensors"))
            has_bin = os.path.isfile(os.path.join(model_name, "pytorch_model.bin"))
            if use_safetensors is None and not has_safe and has_bin:
                use_safetensors = False
        model_kwargs = {"local_files_only": bool(local_files_only)}
        if use_safetensors is not None:
            model_kwargs["use_safetensors"] = bool(use_safetensors)
        logger.info(
            "Loading CLIP model=%s local_dir=%s local_files_only=%s use_safetensors=%s",
            model_name,
            is_local,
            local_files_only,
            use_safetensors,
        )
        self._model = CLIPModel.from_pretrained(model_name, **model_kwargs).to(device).eval()
        self._processor = CLIPProcessor.from_pretrained(model_name, local_files_only=bool(local_files_only))
        self.dim = int(self._model.config.projection_dim)
        self._head = None
        if head_checkpoint:
            from vlzsreid.embedding.reid_head import load_head

            head, meta = load_head(head_checkpoint, device=device)
            if int(meta.get("in_dim", self.dim)) != self.dim:
                raise ValueError(
                    f"ReID head expects in_dim={meta.get('in_dim')}, but CLIP dim={self.dim}"
                )
            self._head = head
            self.dim = int(meta.get("out_dim", self.dim))
            self.name += "+reid_head"
            logger.info("Loaded ReID head %s (in=%d out=%d)", head_checkpoint, meta.get("in_dim"), self.dim)
        self._lock = threading.Lock()

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)

        torch = self._torch
        outputs: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                rgb = [
                    self._Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    for image in batch
                ]
                inputs = self._processor(images=rgb, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                feats = self._model.get_image_features(**inputs)
                if hasattr(feats, "pooler_output"):
                    feats = feats.pooler_output
                feats = feats.float()
                if self._head is not None:
                    feats = self._head.forward_features(feats)
                feats = torch.nn.functional.normalize(feats, dim=-1)
                outputs.append(feats.cpu().numpy().astype(np.float32))
        if len(outputs) == 1:
            return outputs[0]
        return np.concatenate(outputs, axis=0)
