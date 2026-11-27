"""Unit and integration tests for DamageAugment AI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from damage_augment_ai.config import load_config
from damage_augment_ai.metrics import evaluate_augmentation_set
from damage_augment_ai.pipeline import DamageAugmentationPipeline
from damage_augment_ai.synthetic_demo import generate_demo_batch, generate_synthetic_sample


class TestDamageAugmentAI(unittest.TestCase):
    def test_deterministic_seeding(self) -> None:
        cfg = load_config(preset="standard")
        pipe1 = DamageAugmentationPipeline(cfg)
        pipe2 = DamageAugmentationPipeline(cfg)
        sample = generate_synthetic_sample(image_id="det_01", seed=77)

        r1 = pipe1.augment_sample(sample, variant_index=2)
        r2 = pipe2.augment_sample(sample, variant_index=2)

        self.assertTrue(np.array_equal(r1.image, r2.image))
        self.assertEqual(len(r1.bboxes), len(r2.bboxes))
        self.assertEqual(r1.applied_transforms, r2.applied_transforms)

    def test_presets_load(self) -> None:
        mild = load_config(preset="mild")
        harsh = load_config(preset="harsh_field")
        night = load_config(preset="night_garage")
        rain = load_config(preset="rain_storm")
        self.assertLess(mild.angle.max_rotation_deg, harsh.angle.max_rotation_deg)
        self.assertLess(mild.lighting.shadow_probability, harsh.lighting.shadow_probability)
        self.assertGreater(night.sensor.iso_noise_prob, mild.sensor.iso_noise_prob)
        self.assertGreater(rain.sensor.rain_haze_prob, mild.sensor.rain_haze_prob)

    def test_bbox_and_mask_integrity(self) -> None:
        cfg = load_config(preset="standard")
        pipe = DamageAugmentationPipeline(cfg)
        sample = generate_synthetic_sample(image_id="box_01", vehicle_type="suv", seed=19)
        res = pipe.augment_sample(sample, variant_index=0)

        h, w = res.image.shape[:2]
        self.assertEqual((h, w), sample.image.shape[:2])
        self.assertIsNotNone(res.mask)
        self.assertEqual(res.mask.shape, (h, w))
        for b in res.bboxes:
            self.assertGreaterEqual(b.x_min, 0.0)
            self.assertGreaterEqual(b.y_min, 0.0)
            self.assertLess(b.x_max, float(w))
            self.assertLess(b.y_max, float(h))
            self.assertGreater(b.area, 0.0)

    def test_batch_export_and_metrics(self) -> None:
        cfg = load_config(preset="standard")
        cfg.variants_per_image = 3
        pipe = DamageAugmentationPipeline(cfg)
        originals = generate_demo_batch()
        augmented = pipe.augment_batch(originals)

        self.assertEqual(len(augmented), len(originals) * 3)
        metrics = evaluate_augmentation_set(originals, augmented)
        self.assertEqual(metrics["expansion_factor"], 3.0)
        self.assertGreater(metrics["bbox_retention_rate"], 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            out_paths = pipe.export_dataset(augmented, Path(tmp))
            self.assertTrue(out_paths["coco_annotations"].exists())
            self.assertTrue(out_paths["manifest"].exists())
            coco = json.loads(out_paths["coco_annotations"].read_text(encoding="utf-8"))
            self.assertEqual(len(coco["images"]), len(augmented))
            self.assertGreater(len(coco["annotations"]), 0)


if __name__ == "__main__":
    unittest.main()
