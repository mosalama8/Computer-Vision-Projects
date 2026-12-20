"""Batch augmentation on the GPU/CPU: small rotation, shift, scale and shear.

NO horizontal or vertical flips, on purpose: Arabic letters are not mirror-symmetric, so a flipped
letter is a different (or invalid) letter and would poison the labels."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def random_affine_batch(x: torch.Tensor, rot: float = 10.0, trans: float = 0.08, scale: float = 0.10,
                        shear: float = 8.0) -> torch.Tensor:
    """x: (N, 1, H, W), background = 1.0 (ink darker). Returns a randomly transformed copy;
    areas pulled in from outside the image are filled with background."""
    n, dev = x.shape[0], x.device

    def u(lo, hi):
        return torch.empty(n, device=dev).uniform_(lo, hi)

    th, sh = torch.deg2rad(u(-rot, rot)), torch.deg2rad(u(-shear, shear))
    s = u(1 - scale, 1 + scale)
    tx, ty = u(-trans, trans) * 2.0, u(-trans, trans) * 2.0          # normalised coordinates span [-1, 1]
    cos, sin = torch.cos(th), torch.sin(th)
    zeros, ones = torch.zeros(n, device=dev), torch.ones(n, device=dev)
    R = torch.stack([torch.stack([cos, -sin], 1), torch.stack([sin, cos], 1)], 1)            # (n, 2, 2)
    Sh = torch.stack([torch.stack([ones, torch.tan(sh)], 1), torch.stack([zeros, ones], 1)], 1)
    A = (R @ Sh) * s.view(n, 1, 1)
    theta = torch.cat([A, torch.stack([tx, ty], 1).unsqueeze(2)], 2)                          # (n, 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    # sample the inverted image so that the zero padding corresponds to background
    return 1.0 - F.grid_sample(1.0 - x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
