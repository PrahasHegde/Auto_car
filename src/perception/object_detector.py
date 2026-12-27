"""Object detection with a fine-tuned YOLO model."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Keep Ultralytics' settings with the other large files. Must be set before importing it.
os.environ.setdefault("YOLO_CONFIG_DIR", r"C:\carla_av\ultralytics")

import numpy as np

CLASS_NAMES = ("vehicle", "pedestrian", "light_red", "light_yellow", "light_green")


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # left, top, right, bottom in pixels

    @property
    def name(self) -> str:
        return CLASS_NAMES[self.class_id]


class ObjectDetector:
    def __init__(self, weights: str | Path, image_size: int, confidence: float, nms_iou: float,
                 device: str = "cuda") -> None:
        from ultralytics import YOLO

        if not Path(weights).exists():
            # Ultralytics would silently download an untrained model of that name.
            raise FileNotFoundError(f"no object weights at {weights}")
        self.model = YOLO(str(weights))
        names = tuple(self.model.names[i] for i in range(len(self.model.names)))
        if names != CLASS_NAMES:
            raise ValueError(f"{weights} was trained for other classes: {names}")
        self.options = {"imgsz": image_size, "conf": confidence, "iou": nms_iou, "device": device,
                        "half": device != "cpu", "verbose": False}

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detections for one BGR image, most confident first."""
        found = self.model.predict(image, **self.options)[0].boxes.cpu().numpy()
        detections = [Detection(int(c), float(s), tuple(float(v) for v in b))
                      for b, s, c in zip(found.xyxy, found.conf, found.cls)]
        return sorted(detections, key=lambda d: -d.confidence)
