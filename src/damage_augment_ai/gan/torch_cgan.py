"""Optional PyTorch DCGAN/cGAN architecture for GPU-accelerated vehicle damage synthesis."""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class TorchDamageGenerator(nn.Module):
        """Conditional DCGAN Generator (latent + condition -> 64x64 RGB damage patch)."""

        def __init__(self, latent_dim: int = 64, cond_dim: int = 3, base_ch: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.ConvTranspose2d(latent_dim + cond_dim, base_ch * 8, 4, 1, 0, bias=False),
                nn.BatchNorm2d(base_ch * 8),
                nn.ReLU(True),
                nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch * 4),
                nn.ReLU(True),
                nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch * 2),
                nn.ReLU(True),
                nn.ConvTranspose2d(base_ch * 2, base_ch, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch),
                nn.ReLU(True),
                nn.ConvTranspose2d(base_ch, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            )

        def forward(self, z: "torch.Tensor", cond: "torch.Tensor") -> "torch.Tensor":
            x = torch.cat([z, cond], dim=1).unsqueeze(-1).unsqueeze(-1)
            return self.net(x)


    class TorchDamageDiscriminator(nn.Module):
        """Conditional PatchGAN Discriminator for 64x64 RGB damage patches."""

        def __init__(self, cond_dim: int = 3, base_ch: int = 64) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3 + cond_dim, base_ch, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch * 4),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(base_ch * 4, base_ch * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch * 8),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(base_ch * 8, 1, 4, 1, 0, bias=False),
                nn.Sigmoid(),
            )

        def forward(self, img: "torch.Tensor", cond: "torch.Tensor") -> "torch.Tensor":
            b, _, h, w = img.shape
            c_map = cond.view(b, -1, 1, 1).expand(b, -1, h, w)
            return self.net(torch.cat([img, c_map], dim=1)).view(-1, 1)
