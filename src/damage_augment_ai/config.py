"""Configuration dataclasses and YAML loader for DamageAugment AI."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
import yaml


@dataclass
class LightingConfig:
    enabled: bool = True
    probability: float = 0.9
    brightness_range: tuple[float, float] = (-0.25, 0.25)
    contrast_range: tuple[float, float] = (0.75, 1.35)
    gamma_range: tuple[float, float] = (0.70, 1.45)
    color_temp_kelvin_shift: tuple[int, int] = (-1800, 1800)
    shadow_probability: float = 0.45
    shadow_opacity_range: tuple[float, float] = (0.25, 0.55)
    glare_probability: float = 0.35
    glare_intensity_range: tuple[float, float] = (0.25, 0.65)


@dataclass
class AngleConfig:
    enabled: bool = True
    probability: float = 0.85
    max_rotation_deg: float = 12.0
    perspective_scale: float = 0.08
    scale_range: tuple[float, float] = (0.85, 1.15)
    horizontal_flip_prob: float = 0.5
    barrel_distortion_prob: float = 0.30
    barrel_k1_range: tuple[float, float] = (-0.15, 0.12)


@dataclass
class VehicleAppearanceConfig:
    enabled: bool = True
    probability: float = 0.80
    paint_hue_shift_deg: tuple[float, float] = (-25.0, 25.0)
    paint_sat_scale: tuple[float, float] = (0.70, 1.30)
    grime_probability: float = 0.35
    grime_intensity_range: tuple[float, float] = (0.15, 0.45)
    clearcoat_glare_prob: float = 0.30


@dataclass
class SensorConfig:
    enabled: bool = True
    probability: float = 0.65
    motion_blur_prob: float = 0.25
    motion_kernel_range: tuple[int, int] = (3, 9)
    iso_noise_prob: float = 0.35
    iso_sigma_range: tuple[float, float] = (4.0, 16.0)
    rain_haze_prob: float = 0.20
    jpeg_artifact_prob: float = 0.30
    jpeg_quality_range: tuple[int, int] = (45, 85)


@dataclass
class AugmentConfig:
    preset: str = "standard"
    seed: int = 42
    variants_per_image: int = 4
    min_bbox_visibility: float = 0.25
    output_format: str = "jpg"
    jpeg_quality: int = 92
    lighting: LightingConfig = field(default_factory=LightingConfig)
    angle: AngleConfig = field(default_factory=AngleConfig)
    vehicle: VehicleAppearanceConfig = field(default_factory=VehicleAppearanceConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)


def _update_dataclass(instance: Any, overrides: dict[str, Any]) -> Any:
    valid_fields = {f.name: f for f in fields(instance)}
    for key, value in overrides.items():
        if key not in valid_fields:
            continue
        current = getattr(instance, key)
        if isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        setattr(instance, key, value)
    return instance


def load_config(
    config_path: str | Path | None = None,
    preset: str | None = None,
) -> AugmentConfig:
    """Load AugmentConfig from YAML file and optionally apply a named preset."""
    cfg = AugmentConfig()
    if config_path is None:
        default_yaml = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        if default_yaml.exists():
            config_path = default_yaml

    raw: dict[str, Any] = {}
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    top_keys = {"preset", "seed", "variants_per_image", "min_bbox_visibility", "output_format", "jpeg_quality"}
    for key in top_keys:
        if key in raw:
            setattr(cfg, key, raw[key])

    if "lighting" in raw:
        _update_dataclass(cfg.lighting, raw["lighting"])
    if "angle" in raw:
        _update_dataclass(cfg.angle, raw["angle"])
    if "vehicle" in raw:
        _update_dataclass(cfg.vehicle, raw["vehicle"])
    if "sensor" in raw:
        _update_dataclass(cfg.sensor, raw["sensor"])

    active_preset = preset or cfg.preset
    cfg.preset = active_preset
    presets = raw.get("presets", {})
    if active_preset in presets and isinstance(presets[active_preset], dict):
        p_overrides = presets[active_preset]
        if "lighting" in p_overrides:
            _update_dataclass(cfg.lighting, p_overrides["lighting"])
        if "angle" in p_overrides:
            _update_dataclass(cfg.angle, p_overrides["angle"])
        if "vehicle" in p_overrides:
            _update_dataclass(cfg.vehicle, p_overrides["vehicle"])
        if "sensor" in p_overrides:
            _update_dataclass(cfg.sensor, p_overrides["sensor"])

    return cfg
