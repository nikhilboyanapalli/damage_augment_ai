"""Pure-NumPy Conditional GAN (cGAN) for vehicle damage patch synthesis & generative augmentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from damage_augment_ai.annotations import AugmentedResult, DamageSample


def _leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def _leaky_relu_grad(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x > 0, 1.0, alpha)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class _LinearLayer:
    """Dense layer with Adam optimizer state in pure NumPy."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        scale = np.sqrt(2.0 / in_dim)
        self.W = (rng.normal(0.0, scale, size=(in_dim, out_dim))).astype(np.float32)
        self.b = np.zeros((1, out_dim), dtype=np.float32)
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.x_cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x_cache = x
        return x @ self.W + self.b

    def backward(self, grad_out: np.ndarray, lr: float, step: int, beta1: float = 0.5, beta2: float = 0.999) -> np.ndarray:
        assert self.x_cache is not None
        gW = self.x_cache.T @ grad_out
        gb = np.sum(grad_out, axis=0, keepdims=True)
        grad_in = grad_out @ self.W.T

        eps = 1e-8
        self.mW = beta1 * self.mW + (1 - beta1) * gW
        self.vW = beta2 * self.vW + (1 - beta2) * (gW * gW)
        mW_hat = self.mW / (1 - beta1 ** step)
        vW_hat = self.vW / (1 - beta2 ** step)
        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

        self.mb = beta1 * self.mb + (1 - beta1) * gb
        self.vb = beta2 * self.vb + (1 - beta2) * (gb * gb)
        mb_hat = self.mb / (1 - beta1 ** step)
        vb_hat = self.vb / (1 - beta2 ** step)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
        return grad_in


@dataclass
class GANTrainingStats:
    g_losses: list[float] = field(default_factory=list)
    d_losses: list[float] = field(default_factory=list)
    d_real_acc: list[float] = field(default_factory=list)
    d_fake_acc: list[float] = field(default_factory=list)


class ConditionalDamageGAN:
    """
    Lightweight Conditional GAN (cGAN) operating on normalized 32x32 RGB vehicle damage patches
    conditioned on [lighting_level, angle_tilt, vehicle_class_norm].
    """

    def __init__(
        self,
        patch_size: int = 32,
        latent_dim: int = 32,
        cond_dim: int = 3,
        seed: int = 42,
    ) -> None:
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.img_dim = patch_size * patch_size * 3
        self.rng = np.random.default_rng(seed)

        # Generator: (latent + cond) -> 128 -> 256 -> img_dim (tanh)
        self.g1 = _LinearLayer(latent_dim + cond_dim, 128, self.rng)
        self.g2 = _LinearLayer(128, 256, self.rng)
        self.g3 = _LinearLayer(256, self.img_dim, self.rng)

        # Discriminator: (img_dim + cond) -> 256 -> 128 -> 1 (sigmoid)
        self.d1 = _LinearLayer(self.img_dim + cond_dim, 256, self.rng)
        self.d2 = _LinearLayer(256, 128, self.rng)
        self.d3 = _LinearLayer(128, 1, self.rng)
        self._step = 0

    def _g_forward(self, z: np.ndarray, cond: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        inp = np.concatenate([z, cond], axis=1)
        h1_pre = self.g1.forward(inp)
        h1 = _leaky_relu(h1_pre)
        h2_pre = self.g2.forward(h1)
        h2 = _leaky_relu(h2_pre)
        out_pre = self.g3.forward(h2)
        out = np.tanh(out_pre)
        return out, (h1_pre, h2_pre, out)

    def _d_forward(self, x_flat: np.ndarray, cond: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        inp = np.concatenate([x_flat, cond], axis=1)
        h1_pre = self.d1.forward(inp)
        h1 = _leaky_relu(h1_pre)
        h2_pre = self.d2.forward(h1)
        h2 = _leaky_relu(h2_pre)
        logits = self.d3.forward(h2)
        probs = _sigmoid(logits)
        return probs, (h1_pre, h2_pre)

    def train(
        self,
        real_patches: np.ndarray,
        real_conds: np.ndarray,
        epochs: int = 60,
        batch_size: int = 16,
        lr_g: float = 0.0004,
        lr_d: float = 0.0004,
    ) -> GANTrainingStats:
        """Train cGAN on real vehicle damage patches (N, H, W, 3) in [0, 255] BGR."""
        n = len(real_patches)
        if n == 0:
            raise ValueError("real_patches must be non-empty")

        x_norm = (real_patches.astype(np.float32) / 127.5) - 1.0
        x_flat_all = x_norm.reshape(n, -1)
        stats = GANTrainingStats()
        eps = 1e-7

        for _ in range(epochs):
            perm = self.rng.permutation(n)
            ep_g, ep_d, ep_ra, ep_fa = [], [], [], []

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                bs = len(idx)
                self._step += 1

                real_x = x_flat_all[idx]
                cond = real_conds[idx].astype(np.float32)
                z = self.rng.normal(0.0, 1.0, size=(bs, self.latent_dim)).astype(np.float32)

                # --- Train Discriminator ---
                fake_x, _ = self._g_forward(z, cond)
                p_real, (dh1_r, dh2_r) = self._d_forward(real_x, cond)
                d_loss_real = -np.mean(np.log(p_real + eps))
                # BCE grad wrt logits: (p - target) / bs
                g_logits_r = (p_real - 0.9) / bs  # label smoothing 0.9
                g_h2_r = self.d3.backward(g_logits_r, lr_d, self._step)
                g_h1_r = self.d2.backward(g_h2_r * _leaky_relu_grad(dh2_r), lr_d, self._step)
                self.d1.backward(g_h1_r * _leaky_relu_grad(dh1_r), lr_d, self._step)

                p_fake, (dh1_f, dh2_f) = self._d_forward(fake_x, cond)
                d_loss_fake = -np.mean(np.log(1.0 - p_fake + eps))
                g_logits_f = (p_fake - 0.0) / bs
                g_h2_f = self.d3.backward(g_logits_f, lr_d, self._step)
                g_h1_f = self.d2.backward(g_h2_f * _leaky_relu_grad(dh2_f), lr_d, self._step)
                self.d1.backward(g_h1_f * _leaky_relu_grad(dh1_f), lr_d, self._step)

                # --- Train Generator ---
                z2 = self.rng.normal(0.0, 1.0, size=(bs, self.latent_dim)).astype(np.float32)
                gen_x, (gh1, gh2, g_out) = self._g_forward(z2, cond)
                p_gen, (dh1_g, dh2_g) = self._d_forward(gen_x, cond)
                g_loss = -np.mean(np.log(p_gen + eps))

                # Backprop through D without updating D weights
                grad_d_logits = (p_gen - 1.0) / bs
                grad_dh2 = (grad_d_logits @ self.d3.W.T) * _leaky_relu_grad(dh2_g)
                grad_dh1 = (grad_dh2 @ self.d2.W.T) * _leaky_relu_grad(dh1_g)
                grad_d_inp = grad_dh1 @ self.d1.W.T
                grad_gen_x = grad_d_inp[:, : self.img_dim]

                # Backprop through tanh + G
                grad_g_out = grad_gen_x * (1.0 - g_out * g_out)
                grad_gh2 = self.g3.backward(grad_g_out, lr_g, self._step)
                grad_gh1 = self.g2.backward(grad_gh2 * _leaky_relu_grad(gh2), lr_g, self._step)
                self.g1.backward(grad_gh1 * _leaky_relu_grad(gh1), lr_g, self._step)

                ep_d.append(float(d_loss_real + d_loss_fake))
                ep_g.append(float(g_loss))
                ep_ra.append(float(np.mean(p_real >= 0.5)))
                ep_fa.append(float(np.mean(p_fake < 0.5)))

            stats.d_losses.append(round(float(np.mean(ep_d)), 4))
            stats.g_losses.append(round(float(np.mean(ep_g)), 4))
            stats.d_real_acc.append(round(float(np.mean(ep_ra)), 4))
            stats.d_fake_acc.append(round(float(np.mean(ep_fa)), 4))

        return stats

    def synthesize_patch(self, cond: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Generate a synthetic 32x32 BGR patch given condition vector (3,)."""
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        z = rng.normal(0.0, 1.0, size=(1, self.latent_dim)).astype(np.float32)
        c = cond.reshape(1, self.cond_dim).astype(np.float32)
        out, _ = self._g_forward(z, c)
        img = ((out.reshape(self.patch_size, self.patch_size, 3) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return img


def extract_damage_patches(
    samples: list[DamageSample],
    patch_size: int = 32,
    augments_per_box: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and lightly jitter real damage bounding-box crops to train the cGAN."""
    rng = np.random.default_rng(seed)
    patches: list[np.ndarray] = []
    conds: list[list[float]] = []
    veh_map = {"sedan": 0.2, "suv": 0.6, "pickup": 0.9, "hatchback": 0.4}

    for s in samples:
        v_code = veh_map.get(s.vehicle_type, 0.5)
        for b in s.bboxes:
            x1, y1 = max(0, int(b.x_min)), max(0, int(b.y_min))
            x2, y2 = min(s.image.shape[1], int(b.x_max)), min(s.image.shape[0], int(b.y_max))
            crop = s.image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            resized = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
            for _ in range(augments_per_box):
                l_shift = float(rng.uniform(-0.25, 0.25))
                a_tilt = float(rng.uniform(-0.20, 0.20))
                jittered = np.clip(resized.astype(np.float32) * (1.0 + l_shift) + rng.normal(0, 4, resized.shape), 0, 255).astype(np.uint8)
                if rng.random() > 0.5:
                    jittered = cv2.flip(jittered, 1)
                patches.append(jittered)
                conds.append([l_shift, a_tilt, v_code])

    return np.array(patches, dtype=np.uint8), np.array(conds, dtype=np.float32)


class GenerativeDamageAugmenter:
    """Blends GAN-synthesized damage texture & lighting variations onto real vehicle damage regions."""

    def __init__(self, gan: ConditionalDamageGAN, blend_alpha: float = 0.35) -> None:
        self.gan = gan
        self.blend_alpha = blend_alpha

    def augment_sample(self, sample: DamageSample, variant_index: int = 0, seed: int = 42) -> AugmentedResult:
        rng = np.random.default_rng(seed + variant_index * 131)
        out = sample.image.copy()
        h, w = out.shape[:2]
        veh_map = {"sedan": 0.2, "suv": 0.6, "pickup": 0.9}
        v_code = veh_map.get(sample.vehicle_type, 0.5)

        l_shift = float(rng.uniform(-0.35, 0.35))
        a_tilt = float(rng.uniform(-0.30, 0.30))
        cond = np.array([l_shift, a_tilt, v_code], dtype=np.float32)

        for b_idx, b in enumerate(sample.bboxes):
            x1, y1 = max(0, int(b.x_min)), max(0, int(b.y_min))
            x2, y2 = min(w, int(b.x_max)), min(h, int(b.y_max))
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            synth_patch = self.gan.synthesize_patch(cond, seed=seed + variant_index * 97 + b_idx)
            upscaled = cv2.resize(synth_patch, (bw, bh), interpolation=cv2.INTER_CUBIC)

            # Soft radial feather mask so GAN texture blends seamlessly into real panel
            yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
            nx = (xx - bw / 2.0) / max(1.0, bw / 2.0)
            ny = (yy - bh / 2.0) / max(1.0, bh / 2.0)
            feather = np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** 0.7
            alpha = (feather * self.blend_alpha)[:, :, None]

            roi = out[y1:y2, x1:x2].astype(np.float32)
            blended = np.clip(roi * (1.0 - alpha) + upscaled.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
            out[y1:y2, x1:x2] = blended

        # Apply subtle global lighting shift matching condition vector
        out = np.clip(out.astype(np.float32) * (1.0 + l_shift * 0.45), 0, 255).astype(np.uint8)

        return AugmentedResult(
            image=out,
            bboxes=list(sample.bboxes),
            mask=sample.mask.copy() if sample.mask is not None else None,
            applied_transforms=[
                {
                    "name": "generative_cgan",
                    "applied": True,
                    "lighting_cond": round(l_shift, 3),
                    "angle_cond": round(a_tilt, 3),
                    "blend_alpha": self.blend_alpha,
                }
            ],
            source_id=sample.image_id,
            variant_index=variant_index,
            vehicle_type=sample.vehicle_type,
        )
