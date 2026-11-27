"""Camera angle, perspective, and lens geometry augmentations with annotation warping."""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from damage_augment_ai.annotations import BoundingBox
from damage_augment_ai.config import AngleConfig


class AngleAugmenter:
    """Simulates handheld smartphone angles, perspective tilt, scale, flip, and wide-angle distortion."""

    def __init__(self, config: AngleConfig, min_bbox_visibility: float = 0.25) -> None:
        self.cfg = config
        self.min_bbox_visibility = min_bbox_visibility

    def apply(
        self,
        image: np.ndarray,
        bboxes: list[BoundingBox],
        mask: np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[BoundingBox], np.ndarray | None, dict[str, Any]]:
        if not self.cfg.enabled or rng.random() > self.cfg.probability:
            return image.copy(), list(bboxes), (mask.copy() if mask is not None else None), {
                "name": "angle",
                "applied": False,
            }

        h, w = image.shape[:2]
        out_img = image.copy()
        out_mask = mask.copy() if mask is not None else None
        out_boxes = list(bboxes)
        details: dict[str, Any] = {"name": "angle", "applied": True}

        # 1. Optional horizontal flip (left/right vehicle symmetry)
        if rng.random() < self.cfg.horizontal_flip_prob:
            out_img = cv2.flip(out_img, 1)
            if out_mask is not None:
                out_mask = cv2.flip(out_mask, 1)
            flipped_boxes: list[BoundingBox] = []
            for b in out_boxes:
                flipped_boxes.append(
                    BoundingBox(
                        x_min=w - 1 - b.x_max,
                        y_min=b.y_min,
                        x_max=w - 1 - b.x_min,
                        y_max=b.y_max,
                        label=b.label,
                        class_id=b.class_id,
                        severity=b.severity,
                    )
                )
            out_boxes = flipped_boxes
            details["horizontal_flip"] = True
        else:
            details["horizontal_flip"] = False

        # 2. Combined affine (rotation + scale) + perspective homography
        angle_deg = float(rng.uniform(-self.cfg.max_rotation_deg, self.cfg.max_rotation_deg))
        scale = float(rng.uniform(*self.cfg.scale_range))
        center = (w / 2.0, h / 2.0)
        M_aff = cv2.getRotationMatrix2D(center, angle_deg, scale)
        M_aff_3x3 = np.vstack([M_aff, [0.0, 0.0, 1.0]])

        p_scale = self.cfg.perspective_scale
        src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        jitter = rng.uniform(-p_scale, p_scale, size=(4, 2)).astype(np.float32)
        jitter[:, 0] *= w
        jitter[:, 1] *= h
        dst_pts = src_pts + jitter
        M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)

        M_total = M_persp @ M_aff_3x3
        out_img = cv2.warpPerspective(
            out_img, M_total, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        if out_mask is not None:
            out_mask = cv2.warpPerspective(
                out_mask, M_total, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

        out_boxes = self._warp_bboxes(out_boxes, M_total, w, h)
        details["rotation_deg"] = round(angle_deg, 2)
        details["scale"] = round(scale, 3)

        # 3. Optional smartphone wide-angle barrel/pincushion distortion
        if rng.random() < self.cfg.barrel_distortion_prob:
            k1 = float(rng.uniform(*self.cfg.barrel_k1_range))
            out_img, out_mask, out_boxes = self._apply_radial_distortion(
                out_img, out_mask, out_boxes, k1, w, h
            )
            details["barrel_k1"] = round(k1, 4)

        return out_img, out_boxes, out_mask, details

    def _warp_bboxes(
        self,
        bboxes: list[BoundingBox],
        M: np.ndarray,
        w: int,
        h: int,
    ) -> list[BoundingBox]:
        warped: list[BoundingBox] = []
        for b in bboxes:
            if b.area <= 0:
                continue
            corners = np.float32(
                [[b.x_min, b.y_min], [b.x_max, b.y_min], [b.x_max, b.y_max], [b.x_min, b.y_max]]
            ).reshape(-1, 1, 2)
            t_corners = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
            x_min = float(np.min(t_corners[:, 0]))
            y_min = float(np.min(t_corners[:, 1]))
            x_max = float(np.max(t_corners[:, 0]))
            y_max = float(np.max(t_corners[:, 1]))

            unclipped_area = max(1e-6, (x_max - x_min) * (y_max - y_min))
            clipped = BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                label=b.label,
                class_id=b.class_id,
                severity=b.severity,
            ).clip(w, h)

            visibility = clipped.area / unclipped_area
            if clipped.width >= 2.0 and clipped.height >= 2.0 and visibility >= self.min_bbox_visibility:
                warped.append(clipped)
        return warped

    def _apply_radial_distortion(
        self,
        img: np.ndarray,
        mask: np.ndarray | None,
        bboxes: list[BoundingBox],
        k1: float,
        w: int,
        h: int,
    ) -> tuple[np.ndarray, np.ndarray | None, list[BoundingBox]]:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        nx = (xx - cx) / max(1.0, cx)
        ny = (yy - cy) / max(1.0, cy)
        r2 = nx * nx + ny * ny
        factor = 1.0 + k1 * r2
        map_x = (nx * factor * cx + cx).astype(np.float32)
        map_y = (ny * factor * cy + cy).astype(np.float32)

        dist_img = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        dist_mask = (
            cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if mask is not None
            else None
        )

        # Approximate bbox update by sampling inverse-mapped boundary points
        updated_boxes: list[BoundingBox] = []
        inv_k1 = -k1
        for b in bboxes:
            xs = np.linspace(b.x_min, b.x_max, 5)
            ys = np.linspace(b.y_min, b.y_max, 5)
            pts_x, pts_y = np.meshgrid(xs, ys)
            px = (pts_x.ravel() - cx) / max(1.0, cx)
            py = (pts_y.ravel() - cy) / max(1.0, cy)
            pr2 = px * px + py * py
            pf = 1.0 + inv_k1 * pr2
            tx = px * pf * cx + cx
            ty = py * pf * cy + cy
            nb = BoundingBox(
                x_min=float(np.min(tx)),
                y_min=float(np.min(ty)),
                x_max=float(np.max(tx)),
                y_max=float(np.max(ty)),
                label=b.label,
                class_id=b.class_id,
                severity=b.severity,
            ).clip(w, h)
            if nb.width >= 2.0 and nb.height >= 2.0:
                updated_boxes.append(nb)

        return dist_img, dist_mask, updated_boxes
