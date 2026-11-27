"""End-to-end demonstration script for DamageAugment AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from damage_augment_ai.config import load_config
from damage_augment_ai.metrics import evaluate_augmentation_set
from damage_augment_ai.pipeline import DamageAugmentationPipeline
from damage_augment_ai.synthetic_demo import generate_demo_batch
from damage_augment_ai.visualize import render_comparison_grid


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "demo_output"
    cfg = load_config(preset="standard")
    cfg.variants_per_image = 4

    pipeline = DamageAugmentationPipeline(cfg)
    originals = generate_demo_batch()
    augmented = pipeline.augment_batch(originals)

    pipeline.export_dataset(augmented, out_dir)
    metrics = evaluate_augmentation_set(originals, augmented)
    (out_dir / "metrics_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    grid_path = render_comparison_grid(originals, augmented, out_dir / "comparison_grid.png")

    print("Demo completed successfully!")
    print("Output directory:", out_dir)
    print("Comparison grid:", grid_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
