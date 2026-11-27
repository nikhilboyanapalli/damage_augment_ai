"""DamageAugment AI: Vehicle Damage Photo Augmenter for Automotive Aftermarket."""

from damage_augment_ai.annotations import AugmentedResult, BoundingBox, DamageSample
from damage_augment_ai.config import AugmentConfig, load_config
from damage_augment_ai.pipeline import DamageAugmentationPipeline

__all__ = [
    "AugmentConfig",
    "AugmentedResult",
    "BoundingBox",
    "DamageAugmentationPipeline",
    "DamageSample",
    "load_config",
]
__version__ = "1.0.0"
