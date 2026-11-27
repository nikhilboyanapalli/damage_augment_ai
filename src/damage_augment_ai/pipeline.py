"""Main orchestration pipeline and dataset exporter for DamageAugment AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from damage_augment_ai.annotations import AugmentedResult, DamageSample
from damage_augment_ai.augmenters import (
    AngleAugmenter,
    LightingAugmenter,
    SensorAugmenter,
    VehicleAppearanceAugmenter,
)
from damage_augment_ai.config import AugmentConfig


class DamageAugmentationPipeline:
    """End-to-end vehicle damage photo augmentation pipeline."""

    def __init__(self, config: AugmentConfig | None = None) -> None:
        self.cfg = config or AugmentConfig()
        self.lighting = LightingAugmenter(self.cfg.lighting)
        self.angle = AngleAugmenter(self.cfg.angle, min_bbox_visibility=self.cfg.min_bbox_visibility)
        self.vehicle = VehicleAppearanceAugmenter(self.cfg.vehicle)
        self.sensor = SensorAugmenter(self.cfg.sensor)

    def _rng_for(self, source_id: str, variant_index: int) -> np.random.Generator:
        # Deterministic per-sample, per-variant seed
        hash_val = sum((i + 1) * ord(ch) for i, ch in enumerate(source_id))
        derived_seed = (self.cfg.seed * 1000003 + hash_val * 97 + variant_index * 7919) & 0xFFFFFFFF
        return np.random.default_rng(derived_seed)

    def augment_sample(self, sample: DamageSample, variant_index: int = 0) -> AugmentedResult:
        rng = self._rng_for(sample.image_id, variant_index)
        transforms: list[dict[str, Any]] = []

        # Stage 1: Geometric / Camera Angle (updates image, bboxes, mask together)
        img, boxes, mask, t_angle = self.angle.apply(sample.image, sample.bboxes, sample.mask, rng)
        transforms.append(t_angle)

        # Stage 2: Vehicle Paint / Surface Appearance (respects damage mask)
        img, t_vehicle = self.vehicle.apply(img, mask, rng)
        transforms.append(t_vehicle)

        # Stage 3: Lighting & Illumination (glare, shadows, color temp, exposure)
        img, t_lighting = self.lighting.apply(img, rng)
        transforms.append(t_lighting)

        # Stage 4: Mobile Sensor & Weather Artifacts (blur, noise, haze, JPEG)
        img, t_sensor = self.sensor.apply(img, rng)
        transforms.append(t_sensor)

        return AugmentedResult(
            image=img,
            bboxes=boxes,
            mask=mask,
            applied_transforms=transforms,
            source_id=sample.image_id,
            variant_index=variant_index,
            vehicle_type=sample.vehicle_type,
        )

    def augment_batch(
        self,
        samples: list[DamageSample],
        variants_per_image: int | None = None,
    ) -> list[AugmentedResult]:
        n_variants = variants_per_image if variants_per_image is not None else self.cfg.variants_per_image
        results: list[AugmentedResult] = []
        for sample in samples:
            for v_idx in range(n_variants):
                results.append(self.augment_sample(sample, variant_index=v_idx))
        return results

    def export_dataset(
        self,
        results: list[AugmentedResult],
        output_dir: str | Path,
    ) -> dict[str, Path]:
        out_root = Path(output_dir)
        img_dir = out_root / "images"
        lbl_dir = out_root / "labels"
        mask_dir = out_root / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        ext = self.cfg.output_format.lower().lstrip(".")
        coco_images: list[dict[str, Any]] = []
        coco_annotations: list[dict[str, Any]] = []
        categories_map: dict[int, str] = {}
        manifest_lines: list[str] = []
        ann_id = 1

        for img_idx, res in enumerate(results, start=1):
            stem = f"{res.source_id}_v{res.variant_index:02d}"
            img_path = img_dir / f"{stem}.{ext}"
            if ext in {"jpg", "jpeg"}:
                cv2.imwrite(str(img_path), res.image, [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.jpeg_quality])
            else:
                cv2.imwrite(str(img_path), res.image)

            h, w = res.image.shape[:2]
            coco_images.append(
                {
                    "id": img_idx,
                    "file_name": f"images/{stem}.{ext}",
                    "width": w,
                    "height": h,
                    "source_id": res.source_id,
                    "variant_index": res.variant_index,
                    "vehicle_type": res.vehicle_type,
                }
            )

            # YOLO label file
            yolo_lines: list[str] = []
            for box in res.bboxes:
                categories_map[box.class_id] = box.label
                cid, cx, cy, bw, bh = box.to_yolo(w, h)
                yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                coco_box = box.to_coco()
                coco_annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_idx,
                        "category_id": box.class_id,
                        "bbox": coco_box["bbox"],
                        "area": coco_box["area"],
                        "iscrowd": 0,
                        "severity": box.severity,
                    }
                )
                ann_id += 1

            (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

            if res.mask is not None:
                cv2.imwrite(str(mask_dir / f"{stem}.png"), res.mask)

            manifest_lines.append(
                json.dumps(
                    {
                        "image": f"images/{stem}.{ext}",
                        "source_id": res.source_id,
                        "variant_index": res.variant_index,
                        "vehicle_type": res.vehicle_type,
                        "num_bboxes": len(res.bboxes),
                        "transforms": res.applied_transforms,
                    }
                )
            )

        coco_payload = {
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": [{"id": cid, "name": name} for cid, name in sorted(categories_map.items())],
        }
        coco_path = out_root / "coco_annotations.json"
        coco_path.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

        manifest_path = out_root / "manifest.jsonl"
        manifest_path.write_text("\n".join(manifest_lines) + ("\n" if manifest_lines else ""), encoding="utf-8")

        return {
            "output_dir": out_root,
            "coco_annotations": coco_path,
            "manifest": manifest_path,
        }
