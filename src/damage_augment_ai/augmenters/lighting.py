"""Lighting and illumination augmentations for real-world vehicle damage submissions."""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from damage_augment_ai.config import LightingConfig


def _kelvin_shift_gains(shift: float) -> tuple[float, float, float]:
    """Approximate BGR channel gains for a color-temperature shift (negative=warm, positive=cool)."""
    norm = np.clip(shift / 2000.0, -1.0, 1.0)
    if norm >= 0:
        # Cooler (overcast / fluorescent shade): boost blue, slightly reduce red
        b_gain = 1.0 + 0.18 * norm
        g_gain = 1.0 + 0.03 * norm
        r_gain = 1.0 - 0.12 * norm
    else:
        # Warmer (golden hour / garage incandescent): boost red/yellow, reduce blue
        warm = -norm
        b_gain = 1.0 - 0.22 * warm
        g_gain = 1.0 + 0.04 * warm
        r_gain = 1.0 + 0.16 * warm
    return (b_gain, g_gain, r_gain)


class LightingAugmenter:
    """Simulates outdoor sunlight, overcast shade, garage lighting, cast shadows, and glare."""

    def __init__(self, config: LightingConfig) -> None:
        self.cfg = config

    def apply(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.cfg.enabled or rng.random() > self.cfg.probability:
            return image.copy(), {"name": "lighting", "applied": False}

        out = image.astype(np.float32)
        h, w = out.shape[:2]
        details: dict[str, Any] = {"name": "lighting", "applied": True}

        # 1. Brightness & Contrast
        brightness = float(rng.uniform(*self.cfg.brightness_range))
        contrast = float(rng.uniform(*self.cfg.contrast_range))
        out = (out - 127.5) * contrast + 127.5 + brightness * 255.0
        out = np.clip(out, 0, 255)
        details["brightness"] = round(brightness, 3)
        details["contrast"] = round(contrast, 3)

        # 2. Gamma correction
        gamma = float(rng.uniform(*self.cfg.gamma_range))
        out = 255.0 * np.power(np.clip(out / 255.0, 0.0, 1.0), 1.0 / gamma)
        details["gamma"] = round(gamma, 3)

        # 3. Color temperature shift
        k_shift = float(rng.uniform(*self.cfg.color_temp_kelvin_shift))
        b_g, g_g, r_g = _kelvin_shift_gains(k_shift)
        out[:, :, 0] *= b_g
        out[:, :, 1] *= g_g
        out[:, :, 2] *= r_g
        out = np.clip(out, 0, 255)
        details["kelvin_shift"] = round(k_shift, 1)

        # 4. Cast shadow polygon with soft penumbra (tree/building/garage door shadow)
        if rng.random() < self.cfg.shadow_probability:
            opacity = float(rng.uniform(*self.cfg.shadow_opacity_range))
            shadow_mask = np.zeros((h, w), dtype=np.float32)
            # Random half-plane or diagonal strip
            x1, y1 = int(rng.integers(0, w)), 0
            x2, y2 = int(rng.integers(0, w)), h
            side = 0 if rng.random() < 0.5 else w
            poly = np.array([[side, 0], [x1, y1], [x2, y2], [side, h]], dtype=np.int32)
            cv2.fillPoly(shadow_mask, [poly], 1.0)
            ksize = max(15, (min(h, w) // 12) | 1)
            shadow_mask = cv2.GaussianBlur(shadow_mask, (ksize, ksize), 0)
            # Shadow slightly cools and darkens
            factor = 1.0 - opacity * shadow_mask[:, :, None]
            out = out * factor
            details["shadow_opacity"] = round(opacity, 3)

        # 5. Directional specular sun glare / hood reflection
        if rng.random() < self.cfg.glare_probability:
            intensity = float(rng.uniform(*self.cfg.glare_intensity_range))
            cx = float(rng.uniform(0.15 * w, 0.85 * w))
            cy = float(rng.uniform(0.10 * h, 0.65 * h))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            rx = float(rng.uniform(0.18 * w, 0.45 * w))
            ry = float(rng.uniform(0.12 * h, 0.35 * h))
            dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            glare = np.exp(-1.8 * dist2) * intensity * 255.0
            out = np.clip(out + glare[:, :, None], 0, 255)
            details["glare_intensity"] = round(intensity, 3)

        return out.astype(np.uint8), details
