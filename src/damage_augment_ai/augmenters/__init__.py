"""Domain-specific augmenters for automotive aftermarket vehicle damage photos."""

from damage_augment_ai.augmenters.angle import AngleAugmenter
from damage_augment_ai.augmenters.lighting import LightingAugmenter
from damage_augment_ai.augmenters.sensor import SensorAugmenter
from damage_augment_ai.augmenters.vehicle import VehicleAppearanceAugmenter

__all__ = [
    "AngleAugmenter",
    "LightingAugmenter",
    "SensorAugmenter",
    "VehicleAppearanceAugmenter",
]
