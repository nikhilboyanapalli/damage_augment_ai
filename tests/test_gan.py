"""Unit tests for the Conditional GAN (cGAN) generative augmentation module."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from damage_augment_ai.gan.numpy_cgan import (
    ConditionalDamageGAN,
    GenerativeDamageAugmenter,
    extract_damage_patches,
)
from damage_augment_ai.synthetic_demo import generate_demo_batch


class TestDamageGAN(unittest.TestCase):
    def test_cgan_training_and_synthesis(self) -> None:
        samples = generate_demo_batch()
        patches, conds = extract_damage_patches(samples, patch_size=32, augments_per_box=6, seed=42)
        self.assertGreater(len(patches), 0)
        self.assertEqual(patches.shape[1:], (32, 32, 3))
        self.assertEqual(conds.shape[1:], (3,))

        gan = ConditionalDamageGAN(patch_size=32, latent_dim=24, cond_dim=3, seed=42)
        stats = gan.train(patches, conds, epochs=12, batch_size=8)
        self.assertEqual(len(stats.g_losses), 12)
        self.assertEqual(len(stats.d_losses), 12)

        synth = gan.synthesize_patch(np.array([0.1, -0.1, 0.2], dtype=np.float32), seed=99)
        self.assertEqual(synth.shape, (32, 32, 3))
        self.assertEqual(synth.dtype, np.uint8)

    def test_generative_augmenter_preserves_boxes(self) -> None:
        samples = generate_demo_batch()
        patches, conds = extract_damage_patches(samples, patch_size=32, augments_per_box=4, seed=7)
        gan = ConditionalDamageGAN(patch_size=32, latent_dim=16, cond_dim=3, seed=7)
        gan.train(patches, conds, epochs=5, batch_size=8)

        aug = GenerativeDamageAugmenter(gan, blend_alpha=0.35)
        res = aug.augment_sample(samples[0], variant_index=1, seed=42)
        self.assertEqual(res.image.shape, samples[0].image.shape)
        self.assertEqual(len(res.bboxes), len(samples[0].bboxes))
        self.assertTrue(res.applied_transforms[0]["applied"])


if __name__ == "__main__":
    unittest.main()
