from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class EmbeddingState:
    patch_embeddings: torch.Tensor | None = None
    patch_grid_hw: tuple[int, int] = (0, 0)
    patch_size: int = 16
    patch_offset: int = 0  # pixel offset to align patch centres with image pixels


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# layer -> (submodules to keep, output stride, patch grid cell size)
_LAYER_CONFIGS = {
    2: (["conv1", "bn1", "relu", "maxpool", "layer1", "layer2"], 8),
    3: (["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3"], 16),
    4: (["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"], 32),
}


class ResNetEmbedder:
    """Spatial patch embeddings from a ResNet-50 layer (2, 3, or 4)."""

    def __init__(self, layer: int) -> None:
        if layer not in _LAYER_CONFIGS:
            raise ValueError(f"layer must be one of {list(_LAYER_CONFIGS)}, got {layer}")
        self.layer = layer
        self._stride = _LAYER_CONFIGS[layer][1]
        self._model: torch.nn.Module | None = None
        self._current_device: str = ""

    def load(self, device: str) -> None:
        if self._model is not None and device == self._current_device:
            return

        import torchvision.models as tvm  # noqa: PLC0415

        attrs = _LAYER_CONFIGS[self.layer][0]
        full = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        self._model = torch.nn.Sequential(*[getattr(full, a) for a in attrs]).to(device)
        self._model.eval()
        self._current_device = device

    def embed(self, image_rgb: np.ndarray) -> EmbeddingState:
        cell = self._stride
        offset = cell // 2
        h, w = image_rgb.shape[:2]
        ph = math.ceil((h + offset) / cell) * cell
        pw = math.ceil((w + offset) / cell) * cell

        padded = np.zeros((ph, pw, 3), dtype=np.uint8)
        padded[:h, :w] = image_rgb
        if ph > h:
            padded[h:, :w] = image_rgb[h - 1 : h, :w]
        if pw > w:
            padded[:h, w:] = image_rgb[:h, w - 1 : w]
        if ph > h and pw > w:
            padded[h:, w:] = image_rgb[h - 1, w - 1]

        mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

        x = (torch.from_numpy(padded).permute(2, 0, 1).float() / 255.0).unsqueeze(0)
        x = (x - mean) / std
        x = x.to(self._current_device)

        with torch.inference_mode():
            features = self._model(x)

        _, _, fh, fw = features.shape
        tokens = features[0].permute(1, 2, 0).reshape(fh * fw, -1)
        tokens = F.normalize(tokens, dim=-1).cpu()

        return EmbeddingState(
            patch_embeddings=tokens,
            patch_grid_hw=(fh, fw),
            patch_size=cell,
            patch_offset=offset,
        )
