"""Sample vehicle damage photo loader and synthetic fallback generator."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from damage_augment_ai.annotations import BoundingBox, DamageSample


SAMPLES_DIR = Path(__file__).resolve().parents[2] / "assets" / "samples"


def generate_synthetic_sample(
    image_id: str = "veh_001",
    vehicle_type: str = "sedan",
    width: int = 640,
    height: int = 420,
    seed: int = 42,
) -> DamageSample:
    """Create a procedural fallback vehicle damage sample when photorealistic assets are absent."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = int(height * 0.42)
    img[:horizon, :] = (195, 185, 175)
    img[horizon:, :] = (78, 76, 74)

    body_color = (175, 130, 85) if vehicle_type == "sedan" else (65, 70, 85)
    bx1, by1 = int(width * 0.12), int(height * 0.28)
    bx2, by2 = int(width * 0.88), int(height * 0.78)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), body_color, -1)

    mask = np.zeros((height, width), dtype=np.uint8)
    dx, dy = int(width * 0.46), int(height * 0.52)
    drx, dry = int(width * 0.065), int(height * 0.055)
    cv2.ellipse(img, (dx, dy), (drx, dry), 12, 0, 360, (70, 65, 60), -1)
    cv2.ellipse(mask, (dx, dy), (drx, dry), 12, 0, 360, 255, -1)

    bboxes = [
        BoundingBox(
            x_min=float(dx - drx - 4),
            y_min=float(dy - dry - 4),
            x_max=float(dx + drx + 4),
            y_max=float(dy + dry + 4),
            label="dent",
            class_id=0,
            severity="moderate",
        )
    ]
    return DamageSample(image=img, bboxes=bboxes, mask=mask, vehicle_type=vehicle_type, image_id=image_id)


def _load_real_sample(
    filename: str,
    image_id: str,
    vehicle_type: str,
    norm_boxes: list[tuple[float, float, float, float, str, int, str]],
) -> DamageSample | None:
    path = SAMPLES_DIR / filename
    if not path.exists():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    bboxes: list[BoundingBox] = []
    for x1n, y1n, x2n, y2n, label, cid, sev in norm_boxes:
        x1, y1 = int(x1n * w), int(y1n * h)
        x2, y2 = int(x2n * w), int(y2n * h)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        bboxes.append(
            BoundingBox(
                x_min=float(x1),
                y_min=float(y1),
                x_max=float(x2),
                y_max=float(y2),
                label=label,
                class_id=cid,
                severity=sev,
            )
        )
    return DamageSample(
        image=img,
        bboxes=bboxes,
        mask=mask,
        vehicle_type=vehicle_type,
        image_id=image_id,
        metadata={"source_asset": filename},
    )


def generate_demo_batch() -> list[DamageSample]:
    """Load photorealistic vehicle damage samples (with procedural fallback if missing)."""
    samples: list[DamageSample] = []

    sedan = _load_real_sample(
        "sedan_door_dent.jpg",
        "claim_sedan_01",
        "sedan",
        [(0.41, 0.50, 0.67, 0.75, "dent_and_scrape", 0, "moderate")],
    )
    suv = _load_real_sample(
        "suv_bumper_scuff.jpg",
        "claim_suv_02",
        "suv",
        [
            (0.50, 0.34, 0.66, 0.55, "paint_scuff", 1, "minor"),
            (0.57, 0.52, 0.73, 0.73, "bumper_crack", 2, "severe"),
        ],
    )

    if sedan is not None:
        samples.append(sedan)
    if suv is not None:
        samples.append(suv)

    if not samples:
        samples.append(generate_synthetic_sample("claim_sedan_01", "sedan", seed=101))
        samples.append(generate_synthetic_sample("claim_suv_02", "suv", seed=202))

    return samples
