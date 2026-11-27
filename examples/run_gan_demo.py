"""End-to-end Generative AI (Conditional GAN) vehicle damage augmentation demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def plot_gan_losses(g_losses: list[float], d_losses: list[float], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    epochs = range(1, len(g_losses) + 1)
    ax.plot(epochs, g_losses, label="Generator Loss (G)", color="#38bdf8", linewidth=2.2)
    ax.plot(epochs, d_losses, label="Discriminator Loss (D)", color="#f59e0b", linewidth=2.2)
    ax.set_title("Conditional DamageGAN Training Convergence", color="#f8fafc", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", color="#cbd5e1")
    ax.set_ylabel("Adversarial BCE Loss", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(alpha=0.2, color="#94a3b8")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "gan_demo_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    originals = generate_demo_batch()
    patches, conds = extract_damage_patches(originals, patch_size=32, augments_per_box=12, seed=42)

    gan = ConditionalDamageGAN(patch_size=32, latent_dim=32, cond_dim=3, seed=42)
    stats = gan.train(patches, conds, epochs=50, batch_size=12, lr_g=0.0004, lr_d=0.0004)

    curve_path = out_dir / "gan_training_curve.png"
    plot_gan_losses(stats.g_losses, stats.d_losses, curve_path)

    # Generate GAN-synthesized damage variants, then pass through geometric/lighting pipeline
    gen_aug = GenerativeDamageAugmenter(gan, blend_alpha=0.35)
    cfg = load_config(preset="standard")
    pipe = DamageAugmentationPipeline(cfg)

    hybrid_results = []
    for orig in originals:
        for v_idx in range(3):
            gan_res = gen_aug.augment_sample(orig, variant_index=v_idx, seed=100 + v_idx)
            # Chain into geometric + lighting + sensor stage for full field robustness
            from damage_augment_ai.annotations import DamageSample
            staged = DamageSample(
                image=gan_res.image,
                bboxes=gan_res.bboxes,
                mask=gan_res.mask,
                vehicle_type=orig.vehicle_type,
                image_id=orig.image_id,
            )
            final_res = pipe.augment_sample(staged, variant_index=v_idx)
            final_res.applied_transforms = gan_res.applied_transforms + final_res.applied_transforms
            hybrid_results.append(final_res)

    pipe.export_dataset(hybrid_results, out_dir)
    grid_path = render_comparison_grid(originals, hybrid_results, out_dir / "gan_comparison_grid.png", max_variants_per_row=3)
    metrics = evaluate_augmentation_set(originals, hybrid_results)
    metrics["gan_training"] = {
        "epochs": len(stats.g_losses),
        "final_g_loss": stats.g_losses[-1],
        "final_d_loss": stats.d_losses[-1],
        "num_training_patches": int(len(patches)),
    }
    (out_dir / "gan_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("GAN Demo completed!")
    print("Training curve:", curve_path)
    print("Comparison grid:", grid_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
