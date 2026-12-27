"""Lane segmentation with a small neural network (LR-ASPP, MobileNetV3 backbone)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # of the pretrained backbone


class LaneNet(nn.Module):
    """RGB uint8 batch (N, 3, H, W) in, lane logits (N, H, W) out."""

    def __init__(self, pretrained_backbone: bool = False) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained_backbone else None
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=weights, num_classes=1)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1) * 255)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images - self.mean) / self.std)["out"][:, 0]


class LearnedLaneDetector:
    def __init__(self, weights: str | Path, device: str, threshold: float = 0.5) -> None:
        self.device = torch.device(device)
        self.half = self.device.type == "cuda"  # half precision saves memory on the GPU
        self.model = LaneNet()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.logit_threshold = float(np.log(threshold / (1 - threshold)))

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Boolean lane mask for one BGR image."""
        rgb = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1)[None]
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            logits = self.model(rgb.to(self.device).float())
        return (logits[0] > self.logit_threshold).cpu().numpy()
