"""Vehicle-type and paint/surface appearance augmentations."""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from damage_augment_ai.config import VehicleAppearanceConfig


class VehicleAppearanceAugmenter:
    """Simulates paint color/finish variations, road grime/dust, and clearcoat reflections."""

    def __init__(self, config: VehicleAppearanceConfig) -> None:
        self.cfg = config

    def apply(
        self,
        image: np.ndarray,
        mask: np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.cfg.enabled or rng.random() > self.cfg.probability:
            return image.copy(), {"name": "vehicle_appearance", "applied": False}

        out = image.copy()
        h, w = out.shape[:2]
        details: dict[str, Any] = {"name": "vehicle_appearance", "applied": True}

        # 1. Paint hue & saturation shift (protects damaged mask region if provided so rust/primer hues stay realistic)
        hue_shift_deg = float(rng.uniform(*self.cfg.paint_hue_shift_deg))
        sat_scale = float(rng.uniform(*self.cfg.paint_sat_scale))
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)

        # OpenCV Hue is [0, 179] representing [0, 360) deg
        hsv_shifted = hsv.copy()
        hsv_shifted[:, :, 0] = (hsv_shifted[:, :, 0] + hue_shift_deg / 2.0) % 180.0
        hsv_shifted[:, :, 1] = np.clip(hsv_shifted[:, :, 1] * sat_scale, 0, 255)
        shifted_bgr = cv2.cvtColor(hsv_shifted.astype(np.uint8), cv2.COLOR_HSV2BGR)

        if mask is not None and np.any(mask > 0):
            # Softly blend so damage interior retains realistic bare metal/rust/scratch appearance
            dmg_alpha = (mask > 0).astype(np.float32)
            dmg_alpha = cv2.GaussianBlur(dmg_alpha, (9, 9), 0)[:, :, None]
            out = (shifted_bgr.astype(np.float32) * (1.0 - 0.7 * dmg_alpha) + out.astype(np.float32) * (0.7 * dmg_alpha)).astype(np.uint8)
        else:
            out = shifted_bgr

        details["paint_hue_shift_deg"] = round(hue_shift_deg, 2)
        details["paint_sat_scale"] = round(sat_scale, 3)

        # 2. Road grime / dust / mud splatter along lower body panels
        if rng.random() < self.cfg.grime_probability:
            intensity = float(rng.uniform(*self.cfg.grime_intensity_range))
            noise = rng.normal(0.0, 1.0, size=(max(16, h // 8), max(16, w // 8))).astype(np.float32)
            noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
            noise = np.clip((noise - noise.min()) / (noise.max() - noise.min() + 1e-6), 0.0, 1.0)
            # Bias grime toward lower 60% of frame (rocker panels, bumpers, wheel arches)
            vert_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] ** 1.5
            grime_alpha = np.clip(noise * vert_grad * intensity, 0.0, 0.75)[:, :, None]
            # Warm brownish-gray road dust color in BGR
            dust_color = np.array([72.0, 86.0, 98.0], dtype=np.float32).reshape(1, 1, 3)
            out = np.clip(out.astype(np.float32) * (1.0 - grime_alpha) + dust_color * grime_alpha, 0, 255).astype(np.uint8)
            details["grime_intensity"] = round(intensity, 3)

        # 3. Clearcoat specular streak (metallic/glossy paint reflection)
        if rng.random() < self.cfg.clearcoat_glare_prob:
            streak = np.zeros((h, w), dtype=np.float32)
            y0 = int(rng.integers(int(0.15 * h), int(0.75 * h)))
            cv2.line(streak, (0, y0), (w - 1, int(y0 + rng.integers(-h // 6, h // 6))), 1.0, thickness=max(3, h // 35))
            k = max(15, (min(h, w) // 15) | 1)
            streak = cv2.GaussianBlur(streak, (k, k), 0)
            out = np.clip(out.astype(np.float32) + streak[:, :, None] * 48.0, 0, 255).astype(np.uint8)
            details["clearcoat_streak"] = True

        return out, details
