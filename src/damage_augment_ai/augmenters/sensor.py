"""Mobile camera sensor, weather haze, and compression artifact augmentations."""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from damage_augment_ai.config import SensorConfig


class SensorAugmenter:
    """Simulates handheld motion blur, ISO low-light noise, rain haze, and JPEG compression."""

    def __init__(self, config: SensorConfig) -> None:
        self.cfg = config

    def apply(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.cfg.enabled or rng.random() > self.cfg.probability:
            return image.copy(), {"name": "sensor", "applied": False}

        out = image.copy()
        h, w = out.shape[:2]
        details: dict[str, Any] = {"name": "sensor", "applied": True}

        # 1. Directional handheld motion blur
        if rng.random() < self.cfg.motion_blur_prob:
            k = int(rng.integers(self.cfg.motion_kernel_range[0], self.cfg.motion_kernel_range[1] + 1))
            k = max(3, k | 1)
            kernel = np.zeros((k, k), dtype=np.float32)
            angle = float(rng.uniform(0, 180))
            kernel[k // 2, :] = 1.0
            M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
            kernel = cv2.warpAffine(kernel, M, (k, k))
            kernel_sum = kernel.sum()
            if kernel_sum > 0:
                kernel /= kernel_sum
                out = cv2.filter2D(out, -1, kernel)
                details["motion_blur_kernel"] = k

        # 2. Rain / mist atmospheric haze
        if rng.random() < self.cfg.rain_haze_prob:
            haze_alpha = float(rng.uniform(0.10, 0.28))
            haze_layer = np.full((h, w, 3), 215.0, dtype=np.float32)
            out = np.clip(out.astype(np.float32) * (1.0 - haze_alpha) + haze_layer * haze_alpha, 0, 255).astype(np.uint8)
            details["rain_haze_alpha"] = round(haze_alpha, 3)

        # 3. Low-light ISO sensor noise
        if rng.random() < self.cfg.iso_noise_prob:
            sigma = float(rng.uniform(*self.cfg.iso_sigma_range))
            noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            details["iso_sigma"] = round(sigma, 2)

        # 4. Mobile upload JPEG compression artifacts
        if rng.random() < self.cfg.jpeg_artifact_prob:
            q = int(rng.integers(self.cfg.jpeg_quality_range[0], self.cfg.jpeg_quality_range[1] + 1))
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    out = dec
                    details["jpeg_quality"] = q

        return out, details
