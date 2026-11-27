"""Annotation-aware data models for vehicle damage images, bounding boxes, and masks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates [x_min, y_min, x_max, y_max]."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str = "damage"
    class_id: int = 0
    severity: str = "moderate"

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    @property
    def area(self) -> float:
        return self.width * self.height

    def clip(self, img_w: int, img_h: int) -> BoundingBox:
        return BoundingBox(
            x_min=float(np.clip(self.x_min, 0, img_w - 1)),
            y_min=float(np.clip(self.y_min, 0, img_h - 1)),
            x_max=float(np.clip(self.x_max, 0, img_w - 1)),
            y_max=float(np.clip(self.y_max, 0, img_h - 1)),
            label=self.label,
            class_id=self.class_id,
            severity=self.severity,
        )

    def to_yolo(self, img_w: int, img_h: int) -> tuple[int, float, float, float, float]:
        cx = ((self.x_min + self.x_max) / 2.0) / img_w
        cy = ((self.y_min + self.y_max) / 2.0) / img_h
        w = self.width / img_w
        h = self.height / img_h
        return (self.class_id, cx, cy, w, h)

    def to_coco(self) -> dict[str, Any]:
        return {
            "bbox": [round(self.x_min, 2), round(self.y_min, 2), round(self.width, 2), round(self.height, 2)],
            "category_id": self.class_id,
            "label": self.label,
            "severity": self.severity,
            "area": round(self.area, 2),
        }

    @classmethod
    def from_yolo(
        cls,
        class_id: int,
        cx: float,
        cy: float,
        w: float,
        h: float,
        img_w: int,
        img_h: int,
        label: str = "damage",
    ) -> BoundingBox:
        bw = w * img_w
        bh = h * img_h
        x_min = cx * img_w - bw / 2.0
        y_min = cy * img_h - bh / 2.0
        return cls(
            x_min=x_min,
            y_min=y_min,
            x_max=x_min + bw,
            y_max=y_min + bh,
            label=label,
            class_id=class_id,
        )


@dataclass
class DamageSample:
    """Input vehicle damage photo with optional bounding boxes, damage mask, and metadata."""

    image: np.ndarray  # BGR uint8 HxWx3
    bboxes: list[BoundingBox] = field(default_factory=list)
    mask: np.ndarray | None = None  # HxW uint8 binary or instance mask
    vehicle_type: str = "sedan"
    image_id: str = "sample_001"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AugmentedResult:
    """Output from the augmentation pipeline including transform provenance."""

    image: np.ndarray
    bboxes: list[BoundingBox]
    mask: np.ndarray | None
    applied_transforms: list[dict[str, Any]]
    source_id: str
    variant_index: int
    vehicle_type: str
