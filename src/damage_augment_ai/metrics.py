"""Quantitative augmentation diversity, fidelity, and label-retention metrics."""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from damage_augment_ai.annotations import AugmentedResult, DamageSample


def _image_stats(img: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    luminance = float(np.mean(gray))
    contrast_rms = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    # Hasler & Susstrunk colorfulness metric
    b, g, r = cv2.split(img.astype(np.float32))
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    std_root = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean_root = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    colorfulness = float(std_root + 0.3 * mean_root)

    return {
        "luminance": luminance,
        "contrast_rms": contrast_rms,
        "sharpness": sharpness,
        "colorfulness": colorfulness,
    }


def evaluate_augmentation_set(
    originals: list[DamageSample],
    augmented: list[AugmentedResult],
) -> dict[str, Any]:
    """Compute diversity, label retention, and photometric shift metrics."""
    orig_map = {s.image_id: s for s in originals}
    orig_stats = [_image_stats(s.image) for s in originals]
    aug_stats = [_image_stats(r.image) for r in augmented]

    # Bbox retention rate
    total_orig_boxes = 0
    total_kept_boxes = 0
    for r in augmented:
        src = orig_map.get(r.source_id)
        if src is not None:
            total_orig_boxes += len(src.bboxes)
            total_kept_boxes += len(r.bboxes)

    bbox_retention = (total_kept_boxes / total_orig_boxes) if total_orig_boxes > 0 else 1.0

    # Domain coverage: count how many distinct lighting/angle/vehicle/sensor transforms were applied
    transform_counts = {"lighting": 0, "angle": 0, "vehicle_appearance": 0, "sensor": 0}
    for r in augmented:
        for t in r.applied_transforms:
            name = t.get("name")
            if name in transform_counts and t.get("applied"):
                transform_counts[name] += 1

    def _spread(stats_list: list[dict[str, float]], key: str) -> dict[str, float]:
        vals = [d[key] for d in stats_list] if stats_list else [0.0]
        return {
            "mean": round(float(np.mean(vals)), 2),
            "std": round(float(np.std(vals)), 2),
            "min": round(float(np.min(vals)), 2),
            "max": round(float(np.max(vals)), 2),
        }

    return {
        "num_originals": len(originals),
        "num_augmented": len(augmented),
        "expansion_factor": round(len(augmented) / max(1, len(originals)), 2),
        "bbox_retention_rate": round(bbox_retention, 4),
        "transform_application_counts": transform_counts,
        "original_photometrics": {
            "luminance": _spread(orig_stats, "luminance"),
            "contrast_rms": _spread(orig_stats, "contrast_rms"),
            "colorfulness": _spread(orig_stats, "colorfulness"),
            "sharpness": _spread(orig_stats, "sharpness"),
        },
        "augmented_photometrics": {
            "luminance": _spread(aug_stats, "luminance"),
            "contrast_rms": _spread(aug_stats, "contrast_rms"),
            "colorfulness": _spread(aug_stats, "colorfulness"),
            "sharpness": _spread(aug_stats, "sharpness"),
        },
    }
