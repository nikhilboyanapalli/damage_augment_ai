"""Command-line interface for DamageAugment AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2

from damage_augment_ai.annotations import BoundingBox, DamageSample
from damage_augment_ai.config import load_config
from damage_augment_ai.gan.numpy_cgan import (
    ConditionalDamageGAN,
    GenerativeDamageAugmenter,
    extract_damage_patches,
)
from damage_augment_ai.metrics import evaluate_augmentation_set
from damage_augment_ai.pipeline import DamageAugmentationPipeline
from damage_augment_ai.synthetic_demo import generate_demo_batch
from damage_augment_ai.visualize import render_comparison_grid
from damage_augment_ai.web_ui import launch_studio_server


def _load_directory_samples(input_dir: Path) -> list[DamageSample]:
    samples: list[DamageSample] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for img_path in sorted(input_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        bboxes: list[BoundingBox] = []
        lbl_path = input_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cid = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                    bboxes.append(BoundingBox.from_yolo(cid, cx, cy, bw, bh, w, h))
        samples.append(DamageSample(image=img, bboxes=bboxes, image_id=img_path.stem))
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="damage-augment", description="DamageAugment AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="Run end-to-end demo, export dataset, metrics, and grid")
    p_demo.add_argument("--output-dir", type=Path, default=Path("demo_output"))
    p_demo.add_argument(
        "--preset",
        type=str,
        default="standard",
        choices=["mild", "standard", "harsh_field", "night_garage", "rain_storm"],
    )
    p_demo.add_argument("--variants", type=int, default=4)

    # gan-demo
    p_gan = sub.add_parser("gan-demo", help="Train Conditional GAN on damage patches and generate hybrid variants")
    p_gan.add_argument("--output-dir", type=Path, default=Path("gan_demo_output"))
    p_gan.add_argument("--epochs", type=int, default=50)
    p_gan.add_argument("--variants", type=int, default=3)

    # augment
    p_aug = sub.add_parser("augment", help="Augment a directory of vehicle damage images (+ optional YOLO .txt)")
    p_aug.add_argument("--input-dir", type=Path, required=True)
    p_aug.add_argument("--output-dir", type=Path, required=True)
    p_aug.add_argument("--config", type=Path, default=None)
    p_aug.add_argument("--preset", type=str, default="standard")
    p_aug.add_argument("--variants", type=int, default=None)

    # ui
    p_ui = sub.add_parser("ui", help="Launch the interactive DamageAugment AI Studio Web UI")
    p_ui.add_argument("--host", type=str, default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "ui":
        launch_studio_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    if args.command == "demo":
        cfg = load_config(preset=args.preset)
        cfg.variants_per_image = args.variants
        pipe = DamageAugmentationPipeline(cfg)
        originals = generate_demo_batch()
        augmented = pipe.augment_batch(originals)
        paths = pipe.export_dataset(augmented, args.output_dir)
        metrics = evaluate_augmentation_set(originals, augmented)
        (args.output_dir / "metrics_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        render_comparison_grid(originals, augmented, args.output_dir / "comparison_grid.png")
        print(json.dumps({"exported": str(paths["output_dir"]), "metrics": metrics}, indent=2))
        return 0

    if args.command == "gan-demo":
        originals = generate_demo_batch()
        patches, conds = extract_damage_patches(originals, patch_size=32, augments_per_box=12, seed=42)
        gan = ConditionalDamageGAN(patch_size=32, latent_dim=32, cond_dim=3, seed=42)
        stats = gan.train(patches, conds, epochs=args.epochs, batch_size=12)
        gen_aug = GenerativeDamageAugmenter(gan, blend_alpha=0.35)
        pipe = DamageAugmentationPipeline(load_config(preset="standard"))
        results = []
        for orig in originals:
            for v_idx in range(args.variants):
                gan_res = gen_aug.augment_sample(orig, variant_index=v_idx, seed=100 + v_idx)
                staged = DamageSample(
                    image=gan_res.image,
                    bboxes=gan_res.bboxes,
                    mask=gan_res.mask,
                    vehicle_type=orig.vehicle_type,
                    image_id=orig.image_id,
                )
                final_res = pipe.augment_sample(staged, variant_index=v_idx)
                final_res.applied_transforms = gan_res.applied_transforms + final_res.applied_transforms
                results.append(final_res)
        pipe.export_dataset(results, args.output_dir)
        render_comparison_grid(originals, results, args.output_dir / "gan_comparison_grid.png", max_variants_per_row=args.variants)
        print(json.dumps({"epochs": args.epochs, "final_g_loss": stats.g_losses[-1], "final_d_loss": stats.d_losses[-1]}, indent=2))
        return 0

    if args.command == "augment":
        cfg = load_config(config_path=args.config, preset=args.preset)
        pipe = DamageAugmentationPipeline(cfg)
        samples = _load_directory_samples(args.input_dir)
        if not samples:
            print(f"No images found in {args.input_dir}")
            return 1
        augmented = pipe.augment_batch(samples, variants_per_image=args.variants)
        paths = pipe.export_dataset(augmented, args.output_dir)
        metrics = evaluate_augmentation_set(samples, augmented)
        (args.output_dir / "metrics_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps({"exported": str(paths["output_dir"]), "metrics": metrics}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
