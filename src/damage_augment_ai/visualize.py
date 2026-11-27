"""Visualization utility to render side-by-side original vs. augmented comparison grids."""

from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from damage_augment_ai.annotations import AugmentedResult, BoundingBox, DamageSample


def _draw_boxes(img_bgr: np.ndarray, bboxes: list[BoundingBox]) -> np.ndarray:
    vis = img_bgr.copy()
    colors = {0: (0, 200, 255), 1: (80, 255, 120), 2: (255, 120, 80)}
    for b in bboxes:
        c = colors.get(b.class_id, (0, 220, 220))
        p1 = (int(round(b.x_min)), int(round(b.y_min)))
        p2 = (int(round(b.x_max)), int(round(b.y_max)))
        cv2.rectangle(vis, p1, p2, c, 2)
        cv2.putText(
            vis,
            f"{b.label}",
            (p1[0], max(14, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            c,
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def render_comparison_grid(
    originals: list[DamageSample],
    augmented: list[AugmentedResult],
    output_path: str | Path,
    max_variants_per_row: int = 3,
) -> Path:
    """Render a grid showing each original image followed by its augmented variants."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[AugmentedResult]] = {}
    for res in augmented:
        grouped.setdefault(res.source_id, []).append(res)

    n_rows = len(originals)
    n_cols = 1 + max_variants_per_row
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.0 * n_rows), squeeze=False)
    fig.patch.set_facecolor("#0f172a")

    for r_idx, orig in enumerate(originals):
        ax0 = axes[r_idx, 0]
        ax0.imshow(_draw_boxes(orig.image, orig.bboxes))
        ax0.set_title(f"Original: {orig.vehicle_type}\n({orig.image_id})", color="#f8fafc", fontsize=10, fontweight="bold")
        ax0.axis("off")

        variants = grouped.get(orig.image_id, [])[:max_variants_per_row]
        for c_idx in range(1, n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx - 1 < len(variants):
                v = variants[c_idx - 1]
                applied = [t["name"].replace("vehicle_appearance", "paint/grime") for t in v.applied_transforms if t.get("applied")]
                tag_str = ", ".join(applied) if applied else "identity"
                ax.imshow(_draw_boxes(v.image, v.bboxes))
                ax.set_title(f"Variant {v.variant_index + 1}\n[{tag_str}]", color="#cbd5e1", fontsize=9)
            ax.axis("off")

    plt.suptitle("DamageAugment AI — Automotive Aftermarket Augmentation Grid", color="#38bdf8", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
